//! Registration of the `poulpy-ckks` extension points.
//!
//! Every homomorphic family forwards to its reference body. The codec is
//! float work whose result must be byte-identical on every backend. That of
//! `f32`, `f64` and `Quad` runs on the device ([`crate::ckks_encode`],
//! [`crate::ckks_decode`]). That of a custom scalar and the refusals are staged
//! through the host and computed by the portable implementation, on the
//! canonical tables.

use poulpy_ckks::{
    CKKSCtBounds, CKKSError, CKKSInfos, CKKSModuleInfos, CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, CKKSResult,
    GLWEPlaintextInfos, GLWEPlaintextMeta, SetCKKSInfos, SetGLWEPlaintextInfos, SlotLayout,
    api::{CKKSEncodingScalar, CKKSPaCoScalar, CKKSShipScalar},
    encoding::{
        ckks_paco_coeff_encodings_host, ckks_ship_coeff_encodings_host, paco_coeff_encodings_staged_tmp_bytes,
        ship_coeff_encodings_staged_tmp_bytes, with_paco_coefficients, with_ship_coefficients,
    },
    layouts::{
        CKKSEncodingBuffer, CKKSEncodingBufferBackendMut, CKKSEncodingBufferBackendRef, CKKSEncodingBufferInfos,
        CKKSEncodingBufferToBackendMut, CKKSEncodingBufferToBackendRef, CKKSPlaintextOwned, PaCoContext, ShipCoeffEncodings,
        ShipPlan, ckks_plaintext_one,
    },
    oep::{
        CKKSEncodingImpl, decode_slot_coefficients, validate_coefficients, validate_decode_slots, validate_slots,
        with_encoding_plans,
    },
    reference::encoding::{CKKSSlotEmbedding, ckks_dequantize_coeffs_into_reference, ckks_quantize_coeffs_into_reference},
    shaping::ShapingProfile,
};
use poulpy_core::{
    ComponentNoise,
    layouts::{
        Base2K, Degree, GLWE, GLWEAlloc, GLWEBackendMut, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEToBackendMut,
        GLWEToBackendRef, IntPolyInfos, LWEInfos, Rank, SetK, TorusPrecision,
    },
};
use poulpy_cpu_portable::ckks_encoding::{EncodingFFTTable, OwnedEncodingPlanSet};
use poulpy_hal::layouts::{Backend, Data};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use poulpy_hal::{
    AlignedBuf,
    layouts::{HostBytesBackend, Module, ModulePlanCache, Ring, ScratchArena, Standard, VecZnxShape},
};

use crate::{
    NTT4x30Gpu,
    ckks_add_sub::{impl_add_cached_one, impl_sub_cached_one},
    ckks_decode::{Twiddles, coeffs_to_slots, dequantize, format_of},
    ckks_encode::{Coefficients, Limbs, Quantization, Verdict, conflict, quantize, transform_max_exponent},
    ckks_phase,
    float::Format,
    hal_impl::{column_mut, column_ref},
    module::handle,
    runtime::{Binding, GpuBuf, GpuMut, GpuRef, GpuRuntime, access, wipe_binding},
};

/// Largest precision the device decodes, that of the 128-bit integers of the host codec.
const MAX_DEVICE_BITS: usize = 127;

// Even the least positive binary128 value times 2^16622 is outside signed i128.
// Above this bound the portable codec decides zero and range errors without narrowing the scale.
const MAX_QUANTIZE_SCALE: usize = 16494 + 127;

type OneKey = (usize, SlotLayout, usize);

/// Unit plaintexts of a module on the ring `Rg`, keyed by radix, slot layout and scale.
struct OnePlaintexts<BE: Backend, Rg: Ring>(Mutex<HashMap<OneKey, Arc<CKKSPlaintextOwned<BE, Rg>>>>);

/// The unit plaintext of add-one and sub-one on the ring `R`, [`ckks_plaintext_one`] of the slot layout, kept by the
/// module: only the first request for a radix, slot layout and scale uploads it.
pub(crate) fn one_plaintext<RT, R>(
    module: &Module<NTT4x30Gpu<RT>>,
    base2k: Base2K,
    slot_layout: SlotLayout,
    log_delta: usize,
) -> CKKSResult<Arc<CKKSPlaintextOwned<NTT4x30Gpu<RT>, R>>>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
{
    // Building the constant uses the device. The access is taken before the
    // cache is locked, as everywhere else: a thread that records holds the
    // device and may ask for the constant.
    let _access = access::shared();
    handle(module)
        .plan_cache()
        .with_or_create::<OnePlaintexts<NTT4x30Gpu<RT>, R>, _, _>(
            || Ok(OnePlaintexts(Mutex::new(HashMap::new()))),
            |cache: &OnePlaintexts<NTT4x30Gpu<RT>, R>| {
                let mut cache = cache.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                let key = (
                    base2k.as_usize(),
                    slot_layout,
                    if slot_layout == SlotLayout::Full { 0 } else { log_delta },
                );
                if let Some(one) = cache.get(&key) {
                    return Ok(one.clone());
                }
                let one = Arc::new(ckks_plaintext_one::<_, R>(module, base2k, slot_layout, log_delta)?);
                cache.insert(key, one.clone());
                Ok(one)
            },
        )
        .map_err(CKKSError::from)?
}

/// The host backend the staged work is typed with: host bytes, `i64` limbs.
type Host = HostBytesBackend;

/// A host copy of the storage of a device plaintext, with the plaintext's own
/// metadata: what the portable encoder reads and writes in its place.
struct Staged<P, R: Ring> {
    pt: P,
    host: GLWE<AlignedBuf, i64, R>,
}

impl<P, R: Ring> Drop for Staged<P, R> {
    fn drop(&mut self) {
        wipe_host_stage(self.host.data_mut().data_mut());
    }
}

fn wipe_host_stage(bytes: &mut [u8]) {
    poulpy_hal::wipe_bytes(bytes);
    #[cfg(test)]
    {
        assert!(bytes.iter().all(|&b| b == 0));
        WIPED_HOST_STAGES.set(WIPED_HOST_STAGES.get() + 1);
    }
}

#[cfg(test)]
thread_local! { pub(crate) static WIPED_HOST_STAGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// Aligned portable-codec input or output, erased on every exit.
struct HostScalars(AlignedBuf);

impl Drop for HostScalars {
    fn drop(&mut self) {
        wipe_host_stage(&mut self.0);
    }
}

/// A zeroed host container with the shape of the device storage `data`.
fn host_like<RT: GpuRuntime, R: Ring, D: Data>(
    module: &Module<NTT4x30Gpu<RT>>,
    data: &GLWE<D, i64, R>,
) -> GLWE<AlignedBuf, i64, R> {
    let shape = data.data().shape();
    let base2k = LWEInfos::base2k(data);
    module.glwe_host_alloc_from_infos(&GLWELayout {
        n: Degree(shape.n() as u32),
        base2k,
        k: TorusPrecision(shape.size() as u32 * base2k.as_u32()),
        rank: Rank(shape.cols() as u32 - 1),
    })
}

/// Visits the visible bytes of the device view and their positions in dense host storage.
fn storage_ranges(shape: VecZnxShape, limbs: usize, mut visit: impl FnMut(usize, std::ops::Range<usize>)) {
    let row = shape.n() * size_of::<i64>();
    if shape.is_dense() {
        visit(0, 0..limbs * shape.cols() * row);
    } else {
        for limb in 0..limbs {
            for col in 0..shape.cols() {
                let start = (limb * shape.cols() + col) * row;
                visit(shape.scalar_offset(col, limb) * size_of::<i64>(), start..start + row);
            }
        }
    }
}

fn download_limbs<BE: Backend<ZnxWord = i64>, R: Ring>(src: &GLWEBackendRef<'_, BE, R>, dst: &mut GLWE<AlignedBuf, i64, R>) {
    storage_ranges(src.data().shape(), dst.data().size(), |offset, range| {
        BE::copy_view_to_host(
            &BE::region_ref(src.data().data(), offset, range.len()),
            &mut dst.data_mut().data_mut()[range],
        );
    });
}

macro_rules! impl_staged {
    ($reference:ty) => {
        impl<P: LWEInfos, R: Ring> LWEInfos for Staged<$reference, R> {
            fn noise(&self) -> Option<ComponentNoise> {
                self.pt.noise()
            }

            fn n(&self) -> Degree {
                self.pt.n()
            }

            fn k(&self) -> TorusPrecision {
                self.pt.k()
            }

            fn base2k(&self) -> Base2K {
                self.pt.base2k()
            }

            fn max_size(&self) -> usize {
                self.pt.max_size()
            }
        }

        impl<P: GLWEInfos, R: Ring> GLWEInfos for Staged<$reference, R> {
            fn rank(&self) -> Rank {
                self.pt.rank()
            }
        }

        impl<P: IntPolyInfos, R: Ring> IntPolyInfos for Staged<$reference, R> {
            fn encoded_k(&self) -> TorusPrecision {
                self.pt.encoded_k()
            }
        }

        impl<P: GLWEPlaintextInfos, R: Ring> GLWEPlaintextInfos for Staged<$reference, R> {
            fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
                self.pt.plaintext_meta()
            }
        }

        impl<P: CKKSInfos, R: Ring> CKKSInfos for Staged<$reference, R> {}

        impl<P, R: Ring> GLWEToBackendRef<Host, R> for Staged<$reference, R> {
            fn to_backend_ref(&self) -> GLWEBackendRef<'_, Host, R> {
                GLWEToBackendRef::<Host, R>::to_backend_ref(&self.host)
            }
        }
    };
}

impl_staged!(&P);
impl_staged!(&mut P);

impl<P: SetGLWEPlaintextInfos, R: Ring> SetGLWEPlaintextInfos for Staged<&mut P, R> {
    fn set_plaintext_meta(&mut self, meta: Option<GLWEPlaintextMeta>) {
        self.pt.set_plaintext_meta(meta)
    }
}

impl<P: SetK, R: Ring> SetK for Staged<&mut P, R> {
    fn set_k(&mut self, k: TorusPrecision) {
        self.pt.set_k(k)
    }
}

impl<P, R: Ring> GLWEToBackendMut<Host, R> for Staged<&mut P, R> {
    fn set_noise(&mut self, _: Option<ComponentNoise>) {}

    fn set_statement(&mut self, _: Option<poulpy_core::layouts::Statement>) {}

    fn to_backend_mut(&mut self) -> GLWEBackendMut<'_, Host, R> {
        GLWEToBackendMut::<Host, R>::to_backend_mut(&mut self.host)
    }

    fn set_canonical(&mut self, _: bool) {}
}

/// The first `len` values of a device encoding buffer, on the host.
fn download<RT: GpuRuntime, F: CKKSEncodingScalar>(data: &GpuRef<'_, RT>, len: usize) -> HostScalars {
    let bytes = len * size_of::<F>();
    let mut host = HostScalars(poulpy_hal::alloc_aligned(bytes));
    data.read_prefix(&mut host.0[..bytes]);
    host
}

fn quantize_host<RT, R, F, P>(module: &Module<NTT4x30Gpu<RT>>, pt: &mut P, host_coeffs: &[u8], len: usize) -> CKKSResult<()>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
{
    // The encoder writes every limb of the plaintext: nothing is read back first.
    let host = host_like(module, &GLWEToBackendRef::<NTT4x30Gpu<RT>, R>::to_backend_ref(pt));
    let mut staged = Staged { pt, host };
    ckks_quantize_coeffs_into_reference::<Host, F, _, R>(&mut staged, &CKKSEncodingBuffer::from_data(host_coeffs, len))
        .map_err(CKKSError::from)?;
    let Staged { pt, host } = &mut staged;
    let mut device = GLWEToBackendMut::<NTT4x30Gpu<RT>, R>::to_backend_mut(*pt);
    storage_ranges(device.data().shape(), host.data().size(), |offset, range| {
        device
            .data_mut()
            .data_mut()
            .region_mut(offset, range.len())
            .write_prefix(&host.data().data()[range]);
    });
    Ok(())
}

/// The quantization of `count` coefficients onto `pt` when the device computes it. The host states every refusal that
/// does not depend on the values.
pub(crate) fn device_quantization<RT, R, P>(pt: &P, count: usize) -> Option<Quantization<R>>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
{
    let (base2k, k, log_delta) = (pt.base2k().as_usize(), pt.encoded_k().as_usize(), pt.log_delta());
    let precision = log_delta.checked_add(pt.log_budget())?;
    let device = GLWEToBackendRef::<NTT4x30Gpu<RT>, R>::to_backend_ref(pt);
    let size = column_ref(device.data(), 0)?.size;
    let served = pt.rank().as_usize() == 0
        && count == pt.n().as_usize()
        && precision > 0
        && log_delta <= MAX_QUANTIZE_SCALE
        && (2..=62).contains(&base2k)
        && k > 0
        && k.div_ceil(base2k) <= size;
    if !served {
        return None;
    }
    match pt.slot_layout() {
        SlotLayout::Full => Some(Quantization::plain(log_delta, precision > 63, base2k, k.div_ceil(base2k))),
        SlotLayout::Replicated(layout) => {
            let profile = ShapingProfile::<R>::try_new(&layout).ok()?;
            let lambda = profile.max_pass_bits().min(126usize.saturating_sub(precision));
            (lambda > 0 && count.is_multiple_of(profile.period())).then(|| Quantization::shaped(log_delta, profile, lambda))
        }
    }
}

/// Writes the checked device values at `coeffs` to `pt`.
pub(crate) fn quantize_device<RT, R, P>(
    module: &Module<NTT4x30Gpu<RT>>,
    pt: &mut P,
    coeffs: &Binding,
    shaping: Option<&Binding>,
    quantization: &Quantization<R>,
    format: Format,
) where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
{
    let (base2k, k, count) = (pt.base2k().as_usize(), pt.encoded_k().as_usize(), pt.n().as_usize());
    {
        let device = GLWEToBackendMut::<NTT4x30Gpu<RT>, R>::to_backend_mut(pt);
        let column = column_mut(device.data(), 0).expect("encoding output storage");
        let mixed = conflict::<RT>(coeffs, &column.binding, format)
            || quantization.shaping.is_some() && shaping.is_some_and(|temp| conflict::<RT>(coeffs, temp, format));
        let copy = mixed.then(|| Coefficients::<RT>::copy_of(coeffs, count, format));
        quantize::<RT, R>(
            module,
            &Limbs { column, base2k, k },
            shaping,
            copy.as_ref().map_or(coeffs, |copy| &copy.data),
            quantization,
            format,
        );
    }
    pt.set_slots(pt.slots().meet(R::SLOTS));
}

// Drop the coefficients and verdict before returning their storage to the plan.
struct PendingEncoding<RT: GpuRuntime> {
    coeffs: Coefficients<RT>,
    verdict: Verdict<RT>,
    work: CodecWorkspace<RT>,
}

impl<RT: GpuRuntime> PendingEncoding<RT> {
    fn store<R, P>(
        self,
        module: &Module<NTT4x30Gpu<RT>>,
        pt: &mut P,
        slots: &GpuRef<'_, RT>,
        quantization: &Quantization<R>,
        format: Format,
    ) where
        R: Ring + CKKSSlotEmbedding,
        P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
    {
        quantize_device::<RT, R, P>(module, pt, &self.coeffs.data, Some(&self.work.shaping), quantization, format);
        self.coeffs.store(slots);
    }
}

fn transformed<RT: GpuRuntime, R: Ring + CKKSSlotEmbedding, F: CKKSEncodingScalar>(
    module: &Module<NTT4x30Gpu<RT>>,
    view: &CKKSEncodingBufferBackendRef<'_, NTT4x30Gpu<RT>, F>,
    count: usize,
    quantization: &Quantization<R>,
    format: Format,
) -> CKKSResult<PendingEncoding<RT>> {
    let len = view.len();
    let slots = view.data.region(0, len * size_of::<F>());
    with_encoding_plans::<NTT4x30Gpu<RT>, F, R, _>(module, |plans| {
        let work = plans.workspace(view.workspace().and_then(GpuRef::binding), len);
        let verdict = Verdict::new(work.flag.clone());
        verdict.check_transform::<R>(&slots, len / 2, format);
        let coeffs = Coefficients::of::<R, F>(&plans.device, &slots, &work.fft, len / 2, format);
        verdict.check_coeffs(&coeffs.data, count, quantization, format);
        Ok(PendingEncoding { coeffs, verdict, work })
    })
}

fn device_dequantization(pt: &(impl CKKSInfos + IntPolyInfos + GLWEInfos), limbs: usize) -> bool {
    let (base2k, k) = (pt.base2k().as_usize(), pt.encoded_k().as_usize());
    pt.rank().as_usize() == 0
        && (1..=MAX_DEVICE_BITS).contains(&(pt.log_delta() + pt.log_budget()))
        && k > 0
        && (1..=64).contains(&base2k)
        && k.div_ceil(base2k) <= limbs
}

fn decode_format<F: CKKSEncodingScalar>(pt: &(impl CKKSInfos + IntPolyInfos), m: usize) -> Option<Format> {
    let format = format_of::<F>()?;
    if !m.is_power_of_two() {
        return None;
    }
    let width = if pt.log_delta() + pt.log_budget() <= 63 { 63 } else { 127 };
    // Each signed limb contributes at most 2^63. The first is shifted by k - base2k,
    // and the sum of all lower weights is at most the first weight.
    let shift = pt.encoded_k().as_usize().saturating_sub(pt.base2k().as_usize());
    let exponent = width.min(64 + shift as i128) - pt.log_delta() as i128;
    (exponent <= i128::from(transform_max_exponent(m, format))).then_some(format)
}

fn decode_transform<RT, R, F, C>(module: &Module<NTT4x30Gpu<RT>>, slots: &mut C, format: Format) -> CKKSResult<()>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    C: CKKSEncodingBufferToBackendMut<NTT4x30Gpu<RT>, F>,
{
    let m = slots.len() / 2;
    with_encoding_plans::<NTT4x30Gpu<RT>, F, R, _>(module, |plans| {
        let mut view = slots.to_backend_mut();
        let work = plans.workspace(view.workspace().and_then(GpuMut::binding), 2 * m);
        coeffs_to_slots::<RT, R, F>(&plans.device, &mut view.data, &work.fft, m, format);
        Ok(())
    })
}

/// Decodes `pt` into planar `slots` without blocking. The portable codec handles scalars and
/// transforms outside the device range on an asynchronously downloaded copy.
///
/// # Errors
/// Invalid shapes and unsupported precisions are rejected before writing `slots`.
pub async fn ckks_decode_slots<RT, R, F, P, C>(module: &Module<NTT4x30Gpu<RT>>, pt: &P, slots: &mut C) -> CKKSResult<()>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendRef<NTT4x30Gpu<RT>, R> + IntPolyInfos,
    C: CKKSEncodingBufferToBackendMut<NTT4x30Gpu<RT>, F>,
{
    let len = slots.len();
    let device = GLWEToBackendRef::<NTT4x30Gpu<RT>, R>::to_backend_ref(pt);
    if let Some(format) = format_of::<F>()
        && device_dequantization(pt, device.data().size())
    {
        decode_slot_coefficients(module, pt, slots)?;
        let m = len / 2;
        if decode_format::<F>(pt, m).is_some() {
            return decode_transform::<RT, R, F, C>(module, slots, format);
        }
        let passed = {
            let view = slots.to_backend_ref();
            let work = with_encoding_plans::<NTT4x30Gpu<RT>, F, R, _>(module, |plans| {
                Ok(plans.workspace(view.workspace().and_then(GpuRef::binding), len))
            })?;
            let verdict = Verdict::<RT>::new(work.flag.clone());
            verdict.check_transform::<R>(&view.data, m, format);
            verdict.holds_async().await
        };
        if passed {
            return decode_transform::<RT, R, F, C>(module, slots, format);
        }
    } else {
        validate_decode_slots::<NTT4x30Gpu<RT>, R>(module, pt, len)?;
    }

    let count = pt.n().as_usize();
    let mut staged = Staged {
        pt,
        host: host_like(module, &device),
    };
    if pt.log_delta() + pt.log_budget() <= MAX_DEVICE_BITS {
        let mut reads = Vec::new();
        storage_ranges(device.data().shape(), staged.host.data().size(), |offset, range| {
            reads.push((device.data().data().region(offset, range.len()).download(), range));
        });
        for (read, range) in reads {
            let mut data = read.await;
            staged.host.data_mut().data_mut()[range].copy_from_slice(&data);
            wipe_host_stage(&mut data);
        }
    }
    let bytes = len * size_of::<F>();
    let mut host = HostScalars(poulpy_hal::alloc_aligned(bytes));
    ckks_dequantize_coeffs_into_reference::<Host, F, _, R>(
        &staged,
        &mut CKKSEncodingBuffer::from_data(&mut host.0[..count * size_of::<F>()], count),
    )?;
    with_encoding_plans::<NTT4x30Gpu<RT>, F, R, _>(module, |plans| {
        let plans = plans.host()?;
        let (map, fft) = plans.for_slots(len / 2)?;
        R::coeffs_to_slots_assign(map, fft, bytemuck::cast_slice_mut(&mut host.0[..bytes]))?;
        Ok(())
    })?;
    slots
        .to_backend_mut()
        .data
        .region_mut(0, bytes)
        .write_prefix(&host.0[..bytes]);
    Ok(())
}

/// The encoding by the host of `slots`, whose values are `host`. On refusal the device still holds the slots.
fn encode_host<RT, R, F, P, C>(
    module: &Module<NTT4x30Gpu<RT>>,
    pt: &mut P,
    slots: &mut C,
    mut host: HostScalars,
    count: usize,
) -> CKKSResult<()>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
    C: CKKSEncodingBufferToBackendMut<NTT4x30Gpu<RT>, F>,
{
    let len = slots.len();
    let bytes = len * size_of::<F>();
    with_encoding_plans::<NTT4x30Gpu<RT>, F, R, _>(module, |plans| {
        let plans = plans.host()?;
        let (map, fft) = plans.for_slots(len / 2)?;
        R::slots_to_coeffs_assign(map, fft, bytemuck::cast_slice_mut(&mut host.0[..bytes]))?;
        Ok(())
    })?;
    quantize_host::<RT, R, F, _>(module, pt, &host.0[..bytes], count)?;
    slots
        .to_backend_mut()
        .data
        .region_mut(0, bytes)
        .write_prefix(&host.0[..bytes]);
    Ok(())
}

/// Encodes planar `slots` into `pt` and replaces them with its coefficients. The range check
/// completes asynchronously before the plaintext is written and its slot kind narrowed to the ring.
///
/// # Errors
/// Invalid shapes and unrepresentable coefficients leave the plaintext and slots unchanged.
pub async fn ckks_encode_slots<RT, R, F, P, C>(module: &Module<NTT4x30Gpu<RT>>, pt: &mut P, slots: &mut C) -> CKKSResult<()>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
    C: CKKSEncodingBufferToBackendMut<NTT4x30Gpu<RT>, F>,
{
    let len = slots.len();
    let count = validate_slots::<NTT4x30Gpu<RT>, R>(module, pt, len)?;
    if let Some(format) = format_of::<F>()
        && let Some(quantization) = device_quantization::<RT, R, P>(pt, count)
    {
        let view = slots.to_backend_ref();
        let pending = transformed::<RT, R, F>(module, &view, count, &quantization, format)?;
        if pending.verdict.holds_async().await {
            pending.store(module, pt, &view.data, &quantization, format);
            return Ok(());
        }
    }
    let host = download_scalars::<RT, F>(&slots.to_backend_ref().data, len).await;
    encode_host::<RT, R, F, P, C>(module, pt, slots, host, count)
        .map_err(|error| error.at_operand_call("ckks_quantize_coeffs_into", "ckks_encode_slots_into"))
}

async fn download_scalars<RT: GpuRuntime, F: CKKSEncodingScalar>(data: &GpuRef<'_, RT>, len: usize) -> HostScalars {
    let mut values = data.region(0, len * size_of::<F>()).download().await;
    let mut host = HostScalars(poulpy_hal::alloc_aligned(values.len()));
    host.0[..values.len()].copy_from_slice(&values);
    wipe_host_stage(&mut values);
    host
}

/// Quantizes one coefficient per polynomial term at the scale of `pt` without blocking.
/// On success the slot kind is narrowed to the ring. Concurrent encodes can share the input.
///
/// # Errors
/// Invalid shapes and unrepresentable coefficients leave the plaintext unchanged.
pub async fn ckks_encode_coeffs<RT, R, F, P, C>(module: &Module<NTT4x30Gpu<RT>>, pt: &mut P, coeffs: &C) -> CKKSResult<()>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
    C: CKKSEncodingBufferToBackendRef<NTT4x30Gpu<RT>, F>,
{
    validate_coefficients("ckks_encode_coeffs_into", module.max_n(), pt, coeffs.len())?;
    // The shared input's auxiliary region cannot be held across an await.
    quantize_coeffs(module, pt, &coeffs.to_backend_ref(), None)
        .await
        .map_err(|error| error.at_operand_call("ckks_quantize_coeffs_into", "ckks_encode_coeffs_into"))
}

async fn quantize_coeffs<RT, R, F, P>(
    module: &Module<NTT4x30Gpu<RT>>,
    pt: &mut P,
    coeffs: &CKKSEncodingBufferBackendRef<'_, NTT4x30Gpu<RT>, F>,
    arena: Option<Binding>,
) -> CKKSResult<()>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
{
    let len = CKKSEncodingBufferInfos::len(coeffs);
    if let Some(format) = format_of::<F>()
        && let Some(quantization) = device_quantization::<RT, R, P>(pt, len)
        && let Some(values) = coeffs.data.region(0, len * size_of::<F>()).binding()
    {
        let work = with_encoding_plans::<NTT4x30Gpu<RT>, F, R, _>(module, |plans| Ok(plans.workspace(arena, len)))?;
        let verdict = Verdict::<RT>::new(work.flag.clone());
        verdict.check_coeffs(&values, len, &quantization, format);
        if verdict.holds_async().await {
            quantize_device::<RT, R, P>(module, pt, &values, Some(&work.shaping), &quantization, format);
            return Ok(());
        }
    }
    let host = download_scalars::<RT, F>(&coeffs.data, len).await;
    quantize_host::<RT, R, F, _>(module, pt, &host.0[..len * size_of::<F>()], len)
}

/// The host transform of the first `len` values of a device buffer: moved to
/// the host, transformed by the portable tables, moved back.
fn transform_assign<RT: GpuRuntime, F: CKKSEncodingScalar>(
    data: &mut GpuMut<'_, RT>,
    len: usize,
    transform: impl FnOnce(&mut [F]) -> anyhow::Result<()>,
) -> CKKSResult<()> {
    let bytes = len * size_of::<F>();
    let mut host = download::<RT, F>(&data.region(0, bytes), len);
    transform(bytemuck::cast_slice_mut(&mut host.0[..bytes])).map_err(CKKSError::from)?;
    data.region_mut(0, bytes).write_prefix(&host.0[..bytes]);
    Ok(())
}

type HostPlans<F> = OwnedEncodingPlanSet<F, EncodingFFTTable<F>>;

/// The transform plans at precision `F`: the twiddles of the device transform, and the tables of the portable one,
/// built by the first transform that runs on the host.
pub struct EncodingPlans<RT: GpuRuntime, F: CKKSEncodingScalar> {
    max_n: usize,
    host: Mutex<Option<Arc<HostPlans<F>>>>,
    pub(crate) device: Twiddles<RT>,
    buffers: CodecPool<RT>,
}

type CodecBuffers<RT> = (GpuBuf<RT>, GpuBuf<RT>);
type CodecPool<RT> = Arc<Mutex<Vec<CodecBuffers<RT>>>>;

struct CodecLayout {
    fft: usize,
    shaping: usize,
    bytes: usize,
}

impl CodecLayout {
    fn new<F>(len: usize) -> Self {
        const OVERFLOW: &str = "CKKS codec workspace size overflow";
        let fft = len
            .checked_mul(size_of::<F>())
            .and_then(|n| n.checked_next_multiple_of(8))
            .expect(OVERFLOW);
        let shaping = len.checked_mul(2 * size_of::<i64>()).expect(OVERFLOW);
        let bytes = fft.checked_add(shaping).and_then(|n| n.checked_add(4)).expect(OVERFLOW);
        Self { fft, shaping, bytes }
    }
}

struct CodecWorkspace<RT: GpuRuntime> {
    fft: Binding,
    shaping: Binding,
    flag: Binding,
    buffers: CodecBuffers<RT>,
    pool: Option<CodecPool<RT>>,
}

impl<RT: GpuRuntime> Drop for CodecWorkspace<RT> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            wipe_binding::<RT>(&self.fft);
            wipe_binding::<RT>(&self.shaping);
        }
        if let Some(pool) = &self.pool {
            pool.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(std::mem::take(&mut self.buffers));
        }
    }
}

impl<RT: GpuRuntime, F: CKKSEncodingScalar> EncodingPlans<RT, F> {
    // A pending operation keeps its own buffers across await, including until cancellation.
    fn workspace(&self, arena: Option<Binding>, len: usize) -> CodecWorkspace<RT> {
        let layout = CodecLayout::new::<F>(len);
        // A graph retains its temporary bindings for every replay, beyond the workspace lease.
        let pool = (!crate::runtime::parked::active() && (arena.is_none() || !RT::native_words())).then(|| self.buffers.clone());
        let (mut direct, mut words) = pool
            .as_ref()
            .and_then(|pool| pool.lock().unwrap_or_else(|e| e.into_inner()).pop())
            .unwrap_or_default();
        let binding = arena.unwrap_or_else(|| {
            if direct.len() == 0 {
                direct = GpuBuf::uninit(CodecLayout::new::<F>(self.max_n).bytes);
            }
            direct.view().binding().expect("direct CKKS workspace")
        });
        let fft = binding.region(0, layout.fft);
        let mut shaping = binding.region(layout.fft, layout.shaping);
        let mut flag = binding.region(layout.bytes - 4, 4);
        // WebGPU cannot bind the FFT together with the atomic verdict or paired f32 shaping words.
        if !RT::native_words() {
            let split = format_of::<F>() == Some(Format::F32);
            if words.len() == 0 {
                let max = CodecLayout::new::<F>(self.max_n);
                words = GpuBuf::uninit(if split { max.bytes - max.fft } else { 4 });
            }
            if split {
                shaping = words.region(0, layout.shaping).binding().expect("encoding shaping");
            }
            wipe_binding::<RT>(&flag);
            flag = words.region(words.len() - 4, 4).binding().expect("encoding verdict");
        }
        CodecWorkspace {
            fft,
            shaping,
            flag,
            buffers: (direct, words),
            pool,
        }
    }

    fn host(&self) -> anyhow::Result<Arc<HostPlans<F>>> {
        let mut host = self.host.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(plans) = &*host {
            return Ok(plans.clone());
        }
        let plans = Arc::new(HostPlans::new(self.max_n)?);
        *host = Some(plans.clone());
        Ok(plans)
    }
}

unsafe impl<RT, R, F> CKKSEncodingImpl<F, R> for NTT4x30Gpu<RT>
where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
{
    type Plans = EncodingPlans<RT, F>;

    fn ckks_encoding_buffer_tmp_bytes(len: usize) -> usize {
        let values = CKKSEncodingBuffer::<GpuBuf<RT>, F>::bytes_of(len);
        if len == 0 || format_of::<F>().is_none() {
            return values;
        }
        Self::scratch_aligned(values)
            .checked_add(CodecLayout::new::<F>(len).bytes)
            .expect("CKKS encoding size overflow")
    }

    fn ckks_encoding_plan_cache(module: &Module<Self>) -> &ModulePlanCache {
        handle(module).plan_cache()
    }

    fn ckks_encoding_plans_create(module: &Module<Self>) -> CKKSResult<Self::Plans> {
        Ok(EncodingPlans {
            max_n: 2 * CKKSModuleInfos::ckks_max_slots::<R>(module),
            host: Mutex::new(None),
            device: Twiddles::new(),
            buffers: Arc::default(),
        })
    }

    fn ckks_quantize_coeffs_into<P>(
        module: &Module<Self>,
        pt: &mut P,
        coeffs: &CKKSEncodingBufferBackendRef<'_, Self, F>,
    ) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendMut<Self, R> + IntPolyInfos + SetCKKSInfos,
    {
        if cfg!(target_family = "wasm") {
            return Err(anyhow::anyhow!("CKKS encoding requires a range check, await ckks_encode_coeffs").into());
        }
        let _access = access::shared();
        let workspace = coeffs.workspace();
        let _guard = workspace.map(GpuRef::lock_codec);
        pollster::block_on(quantize_coeffs(module, pt, coeffs, workspace.and_then(GpuRef::binding)))
    }

    fn ckks_materialize_slots_into<P, C>(module: &Module<Self>, pt: &mut P, slots: &mut C) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendMut<Self, R> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        let len = slots.len();
        let count = validate_slots::<Self, R>(module, pt, len)?;
        if cfg!(target_family = "wasm") {
            return Err(anyhow::anyhow!("CKKS encoding requires a range check, await ckks_encode_slots").into());
        }
        if let Some(format) = format_of::<F>()
            && let Some(quantization) = device_quantization::<RT, R, P>(pt, count)
        {
            let view = slots.to_backend_ref();
            let pending = transformed::<RT, R, F>(module, &view, count, &quantization, format)?;
            if pending.verdict.holds() {
                pending.store(module, pt, &view.data, &quantization, format);
                return Ok(());
            }
        }
        let host = download::<RT, F>(&slots.to_backend_ref().data, len);
        encode_host::<RT, R, F, P, C>(module, pt, slots, host, count)
    }

    fn ckks_dequantize_coeffs_into<P>(
        module: &Module<Self>,
        pt: &P,
        coeffs: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendRef<Self, R> + IntPolyInfos,
    {
        let len = CKKSEncodingBufferInfos::len(coeffs);
        let bytes = len * size_of::<F>();
        let (log_delta, precision) = (pt.log_delta(), pt.log_delta() + pt.log_budget());
        if let Some(format) = format_of::<F>() {
            let device = GLWEToBackendRef::<Self, R>::to_backend_ref(pt);
            let (base2k, k) = (pt.base2k().as_usize(), pt.encoded_k().as_usize());
            // The reference states every refusal.
            if let Some(source) = column_ref(device.data(), 0)
                && len == pt.n().as_usize()
                && device_dequantization(pt, source.size)
            {
                let values = coeffs.data.region_mut(0, bytes);
                let binding = values.binding_overwritten(bytes).expect("encoding buffer storage");
                let wide = precision > 63;
                if conflict::<RT>(&binding, &source.binding, format) {
                    let apart = Coefficients::<RT>::uninit(len, format);
                    dequantize::<RT>(&apart.data, &source, len, base2k, k, log_delta, wide, format);
                    apart.store(&coeffs.data.region(0, bytes));
                } else {
                    dequantize::<RT>(&binding, &source, len, base2k, k, log_delta, wide, format);
                }
                return Ok(());
            }
        }
        let device = GLWEToBackendRef::<Self, R>::to_backend_ref(pt);
        let mut staged = Staged {
            pt,
            host: host_like(module, &device),
        };
        if precision <= MAX_DEVICE_BITS {
            if cfg!(target_family = "wasm") {
                return Err(anyhow::anyhow!("CKKS decoding requires host staging, await ckks_decode_slots").into());
            }
            download_limbs::<Self, R>(&device, &mut staged.host);
        }
        let mut host_coeffs = HostScalars(poulpy_hal::alloc_aligned(bytes));
        ckks_dequantize_coeffs_into_reference::<Host, F, _, R>(
            &staged,
            &mut CKKSEncodingBuffer::from_data(&mut host_coeffs.0[..bytes], len),
        )
        .map_err(CKKSError::from)?;
        coeffs.data.region_mut(0, bytes).write_prefix(&host_coeffs.0[..bytes]);
        Ok(())
    }

    fn ckks_decode_slots_into<P, C>(module: &Module<Self>, pt: &P, slots: &mut C) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendRef<Self, R> + IntPolyInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        let format = decode_format::<F>(pt, slots.len() / 2);
        if cfg!(target_family = "wasm") && format.is_none() {
            validate_decode_slots::<Self, R>(module, pt, slots.len())?;
            return Err(anyhow::anyhow!("CKKS decoding requires a range check, await ckks_decode_slots").into());
        }
        decode_slot_coefficients(module, pt, slots)?;
        if let Some(format) = format {
            return decode_transform::<RT, R, F, C>(module, slots, format);
        }
        <Self as CKKSEncodingImpl<F, R>>::ckks_encoding_buffer_coeffs_to_slots_assign(module, slots)
    }

    fn ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()> {
        if cfg!(target_family = "wasm") {
            return Err(anyhow::anyhow!("CKKS transforms require a blocking range check").into());
        }
        let len = CKKSEncodingBufferInfos::len(values);
        if let Some(format) = format_of::<F>() {
            let slots = values.data.region(0, len * size_of::<F>());
            let work = plans.workspace(values.workspace().and_then(GpuMut::binding), len);
            let verdict = Verdict::<RT>::new(work.flag.clone());
            verdict.check_transform::<R>(&slots, len / 2, format);
            // The portable transform preserves IEEE overflow at each butterfly before the final scaling.
            if verdict.holds() {
                Coefficients::of::<R, F>(&plans.device, &slots, &work.fft, len / 2, format).store(&slots);
                return Ok(());
            }
        }
        let plans = plans.host()?;
        let (map, fft) = plans.for_slots(len / 2)?;
        transform_assign(&mut values.data, len, |values| R::slots_to_coeffs_assign(map, fft, values))
    }

    fn ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()> {
        if cfg!(target_family = "wasm") {
            return Err(anyhow::anyhow!("CKKS transforms require a blocking range check").into());
        }
        let len = CKKSEncodingBufferInfos::len(values);
        if let Some(format) = format_of::<F>() {
            let m = len / 2;
            let work = plans.workspace(values.workspace().and_then(GpuMut::binding), len);
            let verdict = Verdict::<RT>::new(work.flag.clone());
            verdict.check_transform::<R>(&values.data.region(0, len * size_of::<F>()), m, format);
            if verdict.holds() {
                coeffs_to_slots::<RT, R, F>(&plans.device, &mut values.data, &work.fft, m, format);
                return Ok(());
            }
        }
        let plans = plans.host()?;
        let (map, fft) = plans.for_slots(len / 2)?;
        transform_assign(&mut values.data, len, |values| R::coeffs_to_slots_assign(map, fft, values))
    }
}

/// Downloads the active limbs of a coefficient view, including a strided scratch view.
fn coefficients_host<BE: Backend<ZnxWord = i64>>(module: &Module<BE>, ct: &GLWEBackendRef<'_, BE>) -> GLWE<AlignedBuf, i64> {
    let mut host = module.glwe_host_alloc_from_infos(&ct.glwe_layout());
    download_limbs::<BE, Standard>(ct, &mut host);
    host
}

/// The FFT runs beside any normalized input retained by the scheme.
fn coefficient_workspace<BE: Backend>(fft: usize, staging: usize) -> CKKSResult<usize> {
    BE::scratch_aligned(fft)
        .checked_add(staging)
        .ok_or_else(|| anyhow::anyhow!("coefficient encoding scratch size overflow").into())
}

fn split_coefficient_workspace<'a, BE: Backend>(
    scratch: &'a mut ScratchArena<'_, BE>,
    fft: usize,
) -> (ScratchArena<'a, BE>, ScratchArena<'a, BE>) {
    // Every valid input needs staging space. Leave it empty on a short arena
    // so the scheme still diagnoses invalid operands before insufficient scratch.
    let bytes = BE::scratch_aligned(fft).min(scratch.available());
    scratch.borrow().split_at(bytes)
}

/// The families of both rings, registered through the upstream macros, which
/// take a concrete backend type and expand once per ring.
macro_rules! impl_ckks {
    ($be:ty) => {
        // `impl_ckks_reference_full!`, with the cached add-one and sub-one.
        ::poulpy_ckks::impl_ckks_plaintext_vec_reference_full!($be);
        ::poulpy_ckks::impl_ckks_copy_reference_full!($be);
        impl_add_cached_one!($be);
        impl_sub_cached_one!($be);
        ::poulpy_ckks::impl_ckks_round_reference_full!($be);
        ::poulpy_ckks::impl_ckks_replicated_derived_full!($be);
        ::poulpy_ckks::impl_ckks_encryption_reference_full!($be);
        ::poulpy_ckks::impl_ckks_neg_reference_full!($be);
        ::poulpy_ckks::impl_ckks_pow2_reference_full!($be);
        ::poulpy_ckks::impl_ckks_rotate_reference_full!($be);
        ::poulpy_ckks::impl_ckks_inner_sum_reference_full!($be);
        ::poulpy_ckks::impl_ckks_mul_reference_full!($be);
        ::poulpy_ckks::impl_ckks_dot_product_reference_full!($be);
        ::poulpy_ckks::impl_ckks_linear_transformation_reference_full!($be);
        ::poulpy_ckks::impl_ckks_factored_polynomial_evaluation_reference_full!($be);
        ::poulpy_ckks::impl_ckks_polynomial_evaluation_derived_full!($be);
        ::poulpy_ckks::impl_ckks_eval_mod_reference_full!($be);
        ::poulpy_ckks::impl_ckks_add_many_reference_full!($be);
        ::poulpy_ckks::impl_ckks_mul_add_derived_full!($be);
        ::poulpy_ckks::impl_ckks_affine_derived_full!($be);
        ::poulpy_ckks::impl_ckks_mul_sub_derived_full!($be);
        ::poulpy_ckks::impl_ckks_approximation_derived_full!($be);
    };
}

/// The standard-only and cross-ring families.
macro_rules! impl_ckks_standard {
    ($be:ty) => {
        ::poulpy_ckks::impl_ckks_encapsulated_mod_up_reference_full!($be);
        ::poulpy_ckks::impl_ckks_mod_up_first_factor_reference_full!($be);
        ::poulpy_ckks::impl_ckks_conjugate_reference_full!($be);
        ::poulpy_ckks::impl_ckks_imag_reference_full!($be);
        ::poulpy_ckks::impl_ckks_bootstrapping_reference_full!($be);
        ::poulpy_ckks::impl_ckks_fold_layout_reference_full!($be);
        ::poulpy_ckks::impl_ckks_fold_reference_full!($be);
        ::poulpy_ckks::impl_ckks_dft_reference_full!($be);
        ::poulpy_ckks::impl_ckks_dft_matrix_reference_full!($be);
        ::poulpy_ckks::impl_ckks_ci_ring_map_reference_full!($be);
        ::poulpy_ckks::impl_ckks_paco_reference_full!($be);
        ::poulpy_ckks::impl_ckks_ship_reference_full!($be);

        unsafe impl ::poulpy_ckks::oep::CKKSPaCoCoeffEncodingImpl for $be {
            fn ckks_paco_coeff_encodings_tmp_bytes<F, A>(
                module: &Module<$be>,
                context: &PaCoContext<$be, F>,
                input: &A,
            ) -> CKKSResult<usize>
            where
                F: CKKSPaCoScalar,
                $be: CKKSEncodingImpl<F>,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                coefficient_workspace::<$be>(
                    ckks_phase::paco_workspace_bytes::<F>(context.plan())?,
                    paco_coeff_encodings_staged_tmp_bytes(module, input),
                )
            }

            fn ckks_paco_coeff_encodings<F, Src>(
                module: &Module<$be>,
                ct: &Src,
                context: &PaCoContext<$be, F>,
                scratch: &mut ScratchArena<'_, $be>,
            ) -> CKKSResult<[CKKSPlaintextOwned<$be>; 4]>
            where
                F: CKKSPaCoScalar,
                $be: CKKSEncodingImpl<F>,
                Src: GLWEToBackendRef<$be> + CKKSCtBounds,
            {
                let (plan, base2k) = (context.plan(), context.base2k());
                let fft = ckks_phase::paco_workspace_bytes::<F>(plan)?;
                let (mut work, mut staging) = split_coefficient_workspace(scratch, fft);
                with_paco_coefficients(module, base2k, ct, plan, &mut staging, |ct| {
                    if let Some(result) = ckks_phase::paco_coeff_encodings(module, format_of::<F>(), base2k, ct, plan, &mut work)?
                    {
                        return Ok(result);
                    }
                    Ok(ckks_paco_coeff_encodings_host::<$be, _, F>(
                        module,
                        base2k,
                        &coefficients_host(module, ct),
                        plan,
                    )?)
                })
            }
        }

        unsafe impl ::poulpy_ckks::oep::CKKSShipCoeffEncodingImpl for $be {
            fn ckks_ship_coeff_encodings_tmp_bytes<F>(
                module: &Module<$be>,
                base2k: Base2K,
                _complex: bool,
                plan: &ShipPlan,
            ) -> CKKSResult<usize>
            where
                F: CKKSShipScalar,
                $be: CKKSEncodingImpl<F>,
            {
                coefficient_workspace::<$be>(
                    ckks_phase::ship_workspace_bytes::<F>(plan)?,
                    ship_coeff_encodings_staged_tmp_bytes(module, base2k, plan),
                )
            }

            fn ckks_ship_coeff_encodings<F, Src>(
                module: &Module<$be>,
                base2k: Base2K,
                complex: bool,
                ct: &Src,
                plan: &ShipPlan,
                scratch: &mut ScratchArena<'_, $be>,
            ) -> CKKSResult<ShipCoeffEncodings<<$be as poulpy_hal::layouts::Backend>::OwnedBuf, i64>>
            where
                F: CKKSShipScalar,
                $be: CKKSEncodingImpl<F>,
                Src: GLWEToBackendRef<$be> + CKKSCtBounds,
            {
                let fft = ckks_phase::ship_workspace_bytes::<F>(plan)?;
                let (mut work, mut staging) = split_coefficient_workspace(scratch, fft);
                with_ship_coefficients(module, base2k, ct, plan, &mut staging, |ct| {
                    if let Some(result) =
                        ckks_phase::ship_coeff_encodings(module, format_of::<F>(), base2k, complex, ct, plan, &mut work)?
                    {
                        return Ok(result);
                    }
                    Ok(ckks_ship_coeff_encodings_host::<$be, _, F>(
                        module,
                        base2k,
                        complex,
                        &coefficients_host(module, ct),
                        plan,
                    )?)
                })
            }
        }
    };
}

#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
mod wgpu {
    use super::*;
    impl_ckks!(crate::NTT4x30Wgpu);
    impl_ckks_standard!(crate::NTT4x30Wgpu);
}

#[cfg(feature = "enable-cuda")]
mod cuda {
    use super::*;
    impl_ckks!(crate::NTT4x30Cuda);
    impl_ckks_standard!(crate::NTT4x30Cuda);
}

#[cfg(feature = "enable-hip")]
mod hip {
    use super::*;
    impl_ckks!(crate::NTT4x30Hip);
    impl_ckks_standard!(crate::NTT4x30Hip);
}

#[cfg(all(
    test,
    not(target_family = "wasm"),
    any(
        feature = "enable-hip",
        feature = "enable-cuda",
        feature = "enable-vulkan",
        feature = "enable-metal",
        feature = "enable-wgpu"
    )
))]
#[test]
fn replayed_decode_preserves_pending_encoding() {
    use crate::{Replay, tests::Runtime};
    use poulpy_ckks::{Scale, layouts::CKKSPlaintextAlloc, test_suite::parity::helpers::snapshot};
    use poulpy_hal::layouts::Standard;

    type Gpu = NTT4x30Gpu<Runtime>;
    let module = Module::<Gpu>::new(64);
    let plaintext = || {
        let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(32, 52usize.into(), 104usize.into());
        pt.set_meta(GLWEPlaintextMeta {
            scale: Scale::Log(20),
            ..Default::default()
        });
        pt
    };
    let values = std::array::from_fn::<_, 64, _>(|i| i as f32);
    let mut expected = plaintext();
    let mut decoded = CKKSEncodingBuffer::from_host::<Gpu>(&values);
    Gpu::ckks_encode_slots_into(&module, &mut expected, &mut decoded).unwrap();
    let zero = plaintext();
    Gpu::ckks_decode_slots_into(&module, &zero, &mut decoded).unwrap();
    let mut replay = Replay::<Runtime>::record(|| Gpu::ckks_decode_slots_into(&module, &zero, &mut decoded).unwrap());
    assert!(replay.is_graph());
    replay.check();

    for blocking in [true, false] {
        let mut pt = plaintext();
        let slots = CKKSEncodingBuffer::from_host::<Gpu>(&values);
        let view = CKKSEncodingBufferToBackendRef::<Gpu, f32>::to_backend_ref(&slots);
        let q = device_quantization::<Runtime, Standard, _>(&pt, values.len()).unwrap();
        let pending = transformed(&module, &view, values.len(), &q, Format::F32).unwrap();
        replay.replay();
        assert!(if blocking {
            pending.verdict.holds()
        } else {
            pollster::block_on(pending.verdict.holds_async())
        });
        pending.store(&module, &mut pt, &view.data, &q, Format::F32);
        assert!(snapshot::<Gpu, _, Standard>(&expected) == snapshot::<Gpu, _, Standard>(&pt));
    }
}
