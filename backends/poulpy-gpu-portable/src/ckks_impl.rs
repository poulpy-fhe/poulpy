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
    api::{CKKSEncodingOps, CKKSEncodingScalar, CKKSPaCoScalar, CKKSShipScalar},
    encoding::{ckks_paco_coeff_encodings_host, ckks_ship_coeff_encodings_host},
    layouts::{
        CKKSCiphertextAlloc, CKKSEncodingBuffer, CKKSEncodingBufferBackendMut, CKKSEncodingBufferBackendRef,
        CKKSEncodingBufferInfos, CKKSEncodingBufferToBackendMut, CKKSPlaintextOwned, PaCoContext, PaCoPlan, ShipCoeffEncodings,
        ShipPlan, ckks_plaintext_one,
    },
    oep::{CKKSEncodingImpl, decode_slot_coefficients, validate_paco_input, validate_slots, with_encoding_plans},
    reference::encoding::{CKKSSlotEmbedding, ckks_dequantize_coeffs_into_reference, ckks_quantize_coeffs_into_reference},
    shaping::ShapingProfile,
};
use poulpy_core::{
    ComponentNoise, GLWEBytesOf, GLWECopy, GLWENormalize, ScratchArenaTakeGLWE,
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
    api::ModuleN,
    layouts::{HostBytesBackend, Module, ModulePlanCache, Ring, ScratchArena, Standard},
};

use crate::{
    NTT4x30Gpu,
    ckks_add_sub::{impl_add_cached_one, impl_sub_cached_one},
    ckks_decode::{Twiddles, coeffs_to_slots, dequantize, format_of},
    ckks_encode::{Limbs, Quantization, Verdict, quantize, slots_to_coeffs, transform_max_exponent},
    ckks_phase,
    float::Format,
    hal_impl::{column_mut, column_ref},
    module::handle,
    runtime::{Binding, GpuMut, GpuRef, GpuRuntime, access},
};

/// Largest precision the device decodes, that of the 128-bit integers of the host codec.
const MAX_DEVICE_BITS: usize = 127;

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

/// A zeroed host container with the shape of the device storage `data`.
fn host_like<RT: GpuRuntime, R: Ring, D: Data>(
    module: &Module<NTT4x30Gpu<RT>>,
    data: &GLWE<D, i64, R>,
) -> GLWE<AlignedBuf, i64, R> {
    let shape = data.data().shape();
    assert!(shape.is_dense(), "CKKS encoding is staged from dense plaintext storage");
    let base2k = LWEInfos::base2k(data);
    module.glwe_host_alloc_from_infos(&GLWELayout {
        n: Degree(shape.n() as u32),
        base2k,
        k: TorusPrecision(shape.size() as u32 * base2k.as_u32()),
        rank: Rank(shape.cols() as u32 - 1),
    })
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
fn download<RT: GpuRuntime, F: CKKSEncodingScalar>(data: &GpuRef<'_, RT>, len: usize) -> AlignedBuf {
    AlignedBuf::from(data.region(0, len * size_of::<F>()).to_host())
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
    let Staged { pt, host } = staged;
    let mut device = GLWEToBackendMut::<NTT4x30Gpu<RT>, R>::to_backend_mut(pt);
    // Host storage is padded; the device view has the exact length.
    let storage = device.data_mut().data_mut();
    let bytes = storage.len();
    storage.write_prefix(&host.data().data()[..bytes]);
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
    quantization: &Quantization<R>,
    format: Format,
) where
    RT: GpuRuntime,
    R: Ring + CKKSSlotEmbedding,
    P: CKKSPlaintextToBackendMut<NTT4x30Gpu<RT>, R> + IntPolyInfos + SetCKKSInfos,
{
    let (base2k, k) = (pt.base2k().as_usize(), pt.encoded_k().as_usize());
    {
        let device = GLWEToBackendMut::<NTT4x30Gpu<RT>, R>::to_backend_mut(pt);
        let column = column_mut(device.data(), 0).expect("encoding output storage");
        quantize::<RT, R>(module, &Limbs { column, base2k, k }, coeffs, quantization, format);
    }
    pt.set_slots(pt.slots().meet(R::SLOTS));
}

/// The host transform of the first `len` values of a device buffer: moved to
/// the host, transformed by the portable tables, moved back.
fn transform_assign<RT: GpuRuntime, F: CKKSEncodingScalar>(
    data: &mut GpuMut<'_, RT>,
    len: usize,
    transform: impl FnOnce(&mut [F]) -> anyhow::Result<()>,
) -> CKKSResult<()> {
    let bytes = len * size_of::<F>();
    let mut host = AlignedBuf::from(data.region(0, bytes).to_host());
    transform(bytemuck::cast_slice_mut(&mut host[..bytes])).map_err(CKKSError::from)?;
    data.region_mut(0, bytes).write_prefix(&host[..bytes]);
    Ok(())
}

type HostPlans<F> = OwnedEncodingPlanSet<F, EncodingFFTTable<F>>;

/// The transform plans at precision `F`: the twiddles of the device transform, and the tables of the portable one,
/// built by the first transform that runs on the host.
pub struct EncodingPlans<RT: GpuRuntime, F: CKKSEncodingScalar> {
    max_n: usize,
    host: Mutex<Option<Arc<HostPlans<F>>>>,
    pub(crate) device: Twiddles<RT>,
}

impl<RT: GpuRuntime, F: CKKSEncodingScalar> EncodingPlans<RT, F> {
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

    fn ckks_encoding_plan_cache(module: &Module<Self>) -> &ModulePlanCache {
        handle(module).plan_cache()
    }

    fn ckks_encoding_plans_create(module: &Module<Self>) -> CKKSResult<Self::Plans> {
        Ok(EncodingPlans {
            max_n: 2 * CKKSModuleInfos::ckks_max_slots::<R>(module),
            host: Mutex::new(None),
            device: Twiddles::new(),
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
        let len = CKKSEncodingBufferInfos::len(coeffs);
        if let Some(format) = format_of::<F>()
            && let Some(quantization) = device_quantization::<RT, R, P>(pt, len)
            && let Some(values) = coeffs.data.region(0, len * size_of::<F>()).binding()
        {
            let verdict = Verdict::<RT>::new();
            verdict.check_coeffs(&values, len, &quantization, format);
            if verdict.holds() {
                quantize_device::<RT, R, P>(module, pt, &values, &quantization, format);
                return Ok(());
            }
        }
        // The host names the coefficient it refuses.
        let host_coeffs = download::<RT, F>(&coeffs.data, len);
        quantize_host::<RT, R, F, _>(module, pt, &host_coeffs[..], len)
    }

    fn ckks_materialize_slots_into<P, C>(module: &Module<Self>, pt: &mut P, slots: &mut C) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendMut<Self, R> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        let len = slots.len();
        let count = validate_slots::<Self, R>(module, pt, len)?;
        if let Some(format) = format_of::<F>()
            && let Some(quantization) = device_quantization::<RT, R, P>(pt, count)
        {
            let encoded = with_encoding_plans::<Self, F, R, _>(module, |plans| {
                let slots = slots.to_backend_ref().data;
                let verdict = Verdict::<RT>::new();
                verdict.check_transform::<R>(&slots, len / 2, format);
                Ok(slots_to_coeffs::<RT, R, F>(
                    &plans.device,
                    &slots,
                    len / 2,
                    format,
                    |coeffs| {
                        verdict.check_coeffs(coeffs, count, &quantization, format);
                        let holds = verdict.holds();
                        if holds {
                            quantize_device::<RT, R, P>(module, pt, coeffs, &quantization, format);
                        }
                        holds
                    },
                ))
            })?;
            if encoded {
                return Ok(());
            }
        }
        // Keep the transform in the existing host stage through quantization.
        // On refusal the device still holds the original slots.
        let mut host = download::<RT, F>(&slots.to_backend_ref().data, len);
        let bytes = len * size_of::<F>();
        with_encoding_plans::<Self, F, R, _>(module, |plans| {
            let plans = plans.host()?;
            let (map, fft) = plans.for_slots(len / 2)?;
            R::slots_to_coeffs_assign(map, fft, bytemuck::cast_slice_mut(&mut host[..bytes]))?;
            Ok(())
        })?;
        quantize_host::<RT, R, F, _>(module, pt, &host[..bytes], count)?;
        slots.to_backend_mut().data.region_mut(0, bytes).write_prefix(&host[..bytes]);
        Ok(())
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
        if let Some(format) = format_of::<F>() {
            let device = GLWEToBackendRef::<Self, R>::to_backend_ref(pt);
            let (base2k, k) = (pt.base2k().as_usize(), pt.encoded_k().as_usize());
            let (log_delta, precision) = (pt.log_delta(), pt.log_delta() + pt.log_budget());
            // The reference states every refusal.
            if pt.rank().as_usize() == 0
                && len == pt.n().as_usize()
                && (1..=MAX_DEVICE_BITS).contains(&precision)
                && k > 0
                && (1..=64).contains(&base2k)
                && let Some(source) = column_ref(device.data(), 0)
                && k.div_ceil(base2k) <= source.size
            {
                let values = coeffs.data.region_mut(0, bytes);
                let values = values.binding_overwritten(bytes).expect("encoding buffer storage");
                dequantize::<RT>(&values, &source, len, base2k, k, log_delta, precision > 63, format);
                return Ok(());
            }
        }
        let host = {
            let device = GLWEToBackendRef::<Self, R>::to_backend_ref(pt);
            let mut host = host_like(module, &device);
            let storage = device.data().data();
            storage.read_prefix(&mut host.data_mut().data_mut()[..storage.len()]);
            host
        };
        let mut host_coeffs = AlignedBuf::from(vec![0u8; bytes]);
        ckks_dequantize_coeffs_into_reference::<Host, F, _, R>(
            &Staged { pt, host },
            &mut CKKSEncodingBuffer::from_data(&mut host_coeffs[..], len),
        )
        .map_err(CKKSError::from)?;
        coeffs.data.region_mut(0, bytes).write_prefix(&host_coeffs[..bytes]);
        Ok(())
    }

    fn ckks_decode_slots_into<P, C>(module: &Module<Self>, pt: &P, slots: &mut C) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendRef<Self, R> + IntPolyInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        decode_slot_coefficients(module, pt, slots)?;
        let m = slots.len() / 2;
        // Decoding yields a signed 64- or 128-bit integer scaled by 2^-log_delta.
        // This bound lets ordinary decodes queue the FFT without reading a verdict.
        let integer_exp = if pt.log_delta() + pt.log_budget() <= 63 { 63 } else { 127 };
        if let Some(format) = format_of::<F>()
            && integer_exp - pt.log_delta() as i32 <= transform_max_exponent(m, format)
        {
            return with_encoding_plans::<Self, F, R, _>(module, |plans| {
                coeffs_to_slots::<RT, R, F>(&plans.device, &mut slots.to_backend_mut().data, m, format);
                Ok(())
            });
        }
        <Self as CKKSEncodingImpl<F, R>>::ckks_encoding_buffer_coeffs_to_slots_assign(module, slots)
    }

    fn ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()> {
        let len = CKKSEncodingBufferInfos::len(values);
        if let Some(format) = format_of::<F>() {
            let slots = values.data.region(0, len * size_of::<F>());
            let verdict = Verdict::<RT>::new();
            verdict.check_transform::<R>(&slots, len / 2, format);
            // The portable transform preserves IEEE overflow at each butterfly before the final scaling.
            if verdict.holds() {
                slots_to_coeffs::<RT, R, F>(&plans.device, &slots, len / 2, format, |_| true);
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
        let len = CKKSEncodingBufferInfos::len(values);
        if let Some(format) = format_of::<F>() {
            let m = len / 2;
            let verdict = Verdict::<RT>::new();
            verdict.check_transform::<R>(&values.data.region(0, len * size_of::<F>()), m, format);
            if verdict.holds() {
                coeffs_to_slots::<RT, R, F>(&plans.device, &mut values.data, m, format);
                return Ok(());
            }
        }
        let plans = plans.host()?;
        let (map, fft) = plans.for_slots(len / 2)?;
        transform_assign(&mut values.data, len, |values| R::coeffs_to_slots_assign(map, fft, values))
    }
}

/// A copy of the ciphertext `ct`, whose public coefficients the PaCo and SHIP coefficient encodings read.
macro_rules! copied_ciphertext {
    ($module:ident, $ct:ident, $scratch:ident, $stage:ident) => {{
        let mut owned = $module.ckks_ciphertext_alloc_from_infos($ct);
        $module.$stage(&mut owned, $ct, $scratch);
        owned.set_meta_checked($ct.meta())?;
        owned
    }};
}

/// The PaCo coefficient encoding: `device`, that of [`ckks_phase`]. The scheme's host routine encodes a host copy of
/// the ciphertext when `device` does not serve the layout.
fn paco_coeff_encodings<BE, F, Src>(
    module: &Module<BE>,
    ct: &Src,
    plan: &PaCoPlan,
    base2k: Base2K,
    scratch: &mut ScratchArena<'_, BE>,
    device: impl FnOnce(&GLWEBackendRef<'_, BE>, &mut ScratchArena<'_, BE>) -> CKKSResult<Option<[CKKSPlaintextOwned<BE>; 4]>>,
) -> CKKSResult<[CKKSPlaintextOwned<BE>; 4]>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F>,
    Module<BE>: CKKSCiphertextAlloc<BE> + CKKSEncodingOps<BE, F> + GLWECopy<BE> + GLWENormalize<BE>,
    F: CKKSPaCoScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    let layout = ct.glwe_layout();
    let (mut copy, mut work) = scratch.borrow().take_glwe_scratch::<_, Standard>(&layout);
    if ct.is_canonical() {
        if let Some(encoded) = device(&ct.to_backend_ref(), &mut work)? {
            return Ok(encoded);
        }
        module.glwe_copy(&mut copy, ct, &mut work);
    } else {
        module.glwe_normalize(&mut copy, ct, &mut work);
        if let Some(encoded) = device(&copy.to_backend_ref(), &mut work)? {
            return Ok(encoded);
        }
    }
    let mut host = module.glwe_host_alloc_from_infos(&layout);
    let bytes = module.glwe_bytes_of_from_infos(&layout);
    BE::copy_view_to_host(copy.to_backend_ref().data().data(), &mut host.data_mut().data_mut()[..bytes]);
    ckks_paco_coeff_encodings_host::<BE, _, F>(module, base2k, &host, plan).map_err(CKKSError::from)
}

/// The SHIP coefficient encoding, as [`paco_coeff_encodings`].
#[allow(clippy::too_many_arguments)]
fn ship_coeff_encodings<BE, F, Src>(
    module: &Module<BE>,
    ct: &Src,
    plan: &ShipPlan,
    base2k: Base2K,
    complex: bool,
    scratch: &mut ScratchArena<'_, BE>,
    device: impl Fn(&GLWEBackendRef<'_, BE>, &mut ScratchArena<'_, BE>) -> CKKSResult<Option<ShipCoeffEncodings<BE::OwnedBuf, i64>>>,
) -> CKKSResult<ShipCoeffEncodings<BE::OwnedBuf, i64>>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F>,
    Module<BE>: ModuleN + CKKSCiphertextAlloc<BE> + CKKSEncodingOps<BE, F> + GLWECopy<BE>,
    F: CKKSShipScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    if plan.n() > module.n() {
        return Err(CKKSError::from(anyhow::anyhow!(
            "SHIP plan degree {} exceeds the module degree {}",
            plan.n(),
            module.n()
        )));
    }
    if ct.is_canonical()
        && let Some(encoded) = device(&ct.to_backend_ref(), scratch)?
    {
        return Ok(encoded);
    }
    // The copy rounds in the limbs past the width of a lazy ciphertext.
    let copy = copied_ciphertext!(module, ct, scratch, glwe_copy);
    if !ct.is_canonical()
        && let Some(encoded) = device(&GLWEToBackendRef::<BE, Standard>::to_backend_ref(&copy), scratch)?
    {
        return Ok(encoded);
    }
    ckks_ship_coeff_encodings_host::<BE, _, F>(module, base2k, complex, &copy.to_host_owned::<BE>(), plan)
        .map_err(CKKSError::from)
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
                let copy = <$be>::scratch_aligned(module.glwe_bytes_of_from_infos(input));
                let fft = ckks_phase::paco_workspace_bytes::<F>(context.plan())?;
                copy.checked_add(fft.max(GLWENormalize::<$be>::glwe_normalize_tmp_bytes(module)))
                    .ok_or_else(|| anyhow::anyhow!("PaCo coefficient encoding scratch size overflow").into())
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
                validate_paco_input("ckks_paco_coeff_encodings", module, plan, ct)?;
                let bytes = Self::ckks_paco_coeff_encodings_tmp_bytes::<F, _>(module, context, ct)?;
                if scratch.available() < bytes {
                    return Err(anyhow::anyhow!("PaCo coefficient encoding: scratch below its query").into());
                }
                paco_coeff_encodings::<$be, F, Src>(module, ct, plan, base2k, scratch, |ct, work| {
                    ckks_phase::paco_coeff_encodings(module, format_of::<F>(), base2k, ct, plan, work)
                })
            }
        }

        unsafe impl ::poulpy_ckks::oep::CKKSShipCoeffEncodingImpl for $be {
            fn ckks_ship_coeff_encodings_tmp_bytes<F>(
                _module: &Module<$be>,
                _base2k: Base2K,
                _complex: bool,
                plan: &ShipPlan,
            ) -> CKKSResult<usize>
            where
                F: CKKSShipScalar,
                $be: CKKSEncodingImpl<F>,
            {
                ckks_phase::ship_workspace_bytes::<F>(plan)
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
                let bytes = ckks_phase::ship_workspace_bytes::<F>(plan)?;
                if scratch.available() < bytes {
                    return Err(CKKSError::from(anyhow::anyhow!(
                        "insufficient SHIP coefficient encoding scratch"
                    )));
                }
                ship_coeff_encodings::<$be, F, Src>(module, ct, plan, base2k, complex, scratch, |ct, scratch| {
                    ckks_phase::ship_coeff_encodings(module, format_of::<F>(), base2k, complex, ct, plan, scratch)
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
