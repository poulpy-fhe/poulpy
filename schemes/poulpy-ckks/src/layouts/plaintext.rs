use poulpy_core::layouts::IntPolyInfos;
use poulpy_core::{api::TransferInto, layouts::GLWEPlaintextAlloc};
#[cfg(feature = "capture")]
use poulpy_hal::layouts::{EncodedRole, vec_znx_backend_mut};
use poulpy_hal::{AlignedBuf, wipe_bytes};
use std::{
    fmt::{self},
    ops::{Deref, DerefMut},
};

use anyhow::{Context, Result, ensure};
use poulpy_core::layouts::{
    BSGSMeta, Base2K, Degree, GLWE, GLWEInfos, GLWEPlaintext, GLWEPlaintextInfos, GLWEPlaintextMeta,
    GLWEPlaintextReborrowBackendMut, GLWEPlaintextReborrowBackendRef, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, Rank,
    SetBSGSMeta, SetBase2k, SetGLWEPlaintextInfos, SetK, TorusPrecision,
};
use poulpy_hal::layouts::{
    Backend, Data, HostDataMut, HostDataRef, HostStaged, Module, Ring, Standard, VecZnx, ZnxViewMut, ZnxWord, encode_i64_by_limb,
    encode_i128_by_limb,
};

use crate::{CKKSInfos, SetCKKSInfos, SlotLayout, ckks_log_delta};

use super::{CKKSScalar, validation::ensure_coefficients_fit};

/// CKKS plaintext in the ZNX (torus) domain.
pub struct CKKSPlaintext<D: Data, W: ZnxWord, Rg: Ring = Standard> {
    /// Raw GLWE plaintext limb storage; its plaintext metadata holds the CKKS
    /// scale and slot kind.
    pub(crate) inner: GLWEPlaintext<D, W, Rg>,
}

impl<Rg: Ring> CKKSPlaintext<AlignedBuf, i64, Rg> {
    pub(crate) fn check_transfer_degree(&self, max_n: usize) {
        assert!(self.n().as_usize() <= max_n, "CKKS plaintext exceeds module degree");
    }

    /// Uploads an encoded public plaintext. With `capture`, declares its integer column before preparation.
    ///
    /// # Panics
    /// Panics before allocation if the plaintext exceeds the module degree.
    pub fn transfer_to<BE: HostStaged>(&self, module: &Module<BE>) -> CKKSPlaintextOwned<BE, Rg> {
        self.check_transfer_degree(module.max_n());
        let mut inner = module.glwe_plaintext_alloc_from_infos(&self.inner);
        self.inner.transfer_into(&mut inner);
        #[cfg(feature = "capture")]
        BE::declare_encoded(
            module,
            EncodedRole::Plaintext,
            self.base2k().as_usize(),
            &mut vec_znx_backend_mut::<BE, Rg>(inner.data_mut()),
            0,
        );
        CKKSPlaintext::from_inner(inner, self.meta())
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> CKKSPlaintext<D, W, Rg> {
    pub(crate) fn from_inner(inner: GLWEPlaintext<D, W, Rg>, meta: GLWEPlaintextMeta) -> Self {
        let mut pt = Self { inner };
        pt.set_meta(meta);
        pt
    }

    /// Rebuilds this backend-owned plaintext as a host-owned [`CKKSPlaintext<AlignedBuf, W, Rg>`].
    pub fn to_host_owned<BE>(&self) -> CKKSPlaintext<AlignedBuf, W, Rg>
    where
        BE: Backend<OwnedBuf = D, ZnxWord = W>,
    {
        CKKSPlaintext {
            inner: self.inner.to_host_owned::<BE>(),
        }
    }

    /// Formats this backend-owned plaintext through the existing host [`fmt::Display`] implementation.
    pub fn display_host<BE>(&self) -> String
    where
        BE: Backend<OwnedBuf = D, ZnxWord = W>,
    {
        self.to_host_owned::<BE>().to_string()
    }

    /// Replaces the semantic metadata after checking that the plaintext holds
    /// the bits of its scale, as the values of an encoder of unknown magnitude
    /// need. A plaintext of coefficients known to take fewer bits is labelled
    /// with [`SetCKKSInfos::set_meta`].
    ///
    /// This is intended for callers that build plaintext buffers manually.
    /// Normal CKKS operations update metadata themselves. `meta.log_sparsity` is
    /// not read: a plaintext is dense at its own degree.
    pub fn set_meta_checked(&mut self, meta: GLWEPlaintextMeta) -> Result<()> {
        self.check_meta(meta)?;
        self.set_meta(meta);
        Ok(())
    }

    /// The refusal of [`Self::set_meta_checked`], without the write.
    pub(crate) fn check_meta(&self, meta: GLWEPlaintextMeta) -> Result<()> {
        anyhow::ensure!(
            self.k().as_usize() <= self.max_k().as_usize() && ckks_log_delta(&meta) <= self.k().as_usize(),
            crate::CKKSCompositionError::LimbReallocationShrinksBelowMetadata {
                max_k: self.max_k().as_usize(),
                log_delta: ckks_log_delta(&meta),
                base2k: self.base2k().as_usize(),
                requested_limbs: self.max_size(),
            }
        );
        Ok(())
    }
}

impl<BE: Backend, D: Data, Rg: Ring> GLWEToBackendRef<BE, Rg> for CKKSPlaintext<D, BE::ZnxWord, Rg>
where
    GLWEPlaintext<D, BE::ZnxWord, Rg>: GLWEToBackendRef<BE, Rg>,
{
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord, Rg> {
        GLWEToBackendRef::to_backend_ref(&self.inner)
    }
}

impl<BE: Backend, D: Data, Rg: Ring> GLWEToBackendMut<BE, Rg> for CKKSPlaintext<D, BE::ZnxWord, Rg>
where
    GLWEPlaintext<D, BE::ZnxWord, Rg>: GLWEToBackendMut<BE, Rg>,
{
    fn to_backend_mut(&mut self) -> GLWE<BE::BufMut<'_>, BE::ZnxWord, Rg> {
        GLWEToBackendMut::to_backend_mut(&mut self.inner)
    }

    fn set_canonical(&mut self, _canonical: bool) {}

    fn set_noise(&mut self, _metadata: Option<poulpy_core::ComponentNoise>) {}

    fn set_statement(&mut self, _: Option<poulpy_core::layouts::Statement>) {}
}

/// Backend-owned CKKS plaintext: the backend's buffer type and its coefficient word.
pub type CKKSPlaintextOwned<BE, Rg = Standard> = CKKSPlaintext<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord, Rg>;

poulpy_core::view_wrapper!(
    /// Scratch-backed mutable CKKS plaintext view.
    ///
    /// This nominal wrapper contains an ordinary
    /// `CKKSPlaintext<BE::BufMut<'a>, BE::ZnxWord, Rg>`; both its polynomial storage and CKKS
    /// metadata therefore have exactly the same representation as other CKKS
    /// plaintexts.
    CKKSPlaintextViewMut,
    CKKSPlaintext<BE::BufMut<'a>, BE::ZnxWord, Rg>
);
poulpy_core::impl_glwe_infos!(CKKSPlaintextViewMut);
crate::impl_ckks_infos!(ckks_inner CKKSPlaintextViewMut);

impl<'a, BE: poulpy_hal::layouts::Backend + 'a, Rg: Ring> poulpy_core::layouts::IntPolyInfos
    for CKKSPlaintextViewMut<'a, BE, Rg>
{
    fn encoded_k(&self) -> TorusPrecision {
        self.inner.encoded_k()
    }
}

impl<BE: Backend, Rg: Ring> SetBase2k for CKKSPlaintextViewMut<'_, BE, Rg> {
    fn set_base2k(&mut self, base2k: Base2K) {
        SetBase2k::set_base2k(&mut self.inner, base2k);
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> GLWEToBackendRef<BE, Rg> for CKKSPlaintextViewMut<'a, BE, Rg> {
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord, Rg> {
        <GLWEPlaintext<BE::BufMut<'a>, BE::ZnxWord, Rg> as GLWEPlaintextReborrowBackendRef<BE, Rg>>::reborrow_backend_ref(
            &self.inner.inner,
        )
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> GLWEToBackendMut<BE, Rg> for CKKSPlaintextViewMut<'a, BE, Rg> {
    fn to_backend_mut(&mut self) -> GLWE<BE::BufMut<'_>, BE::ZnxWord, Rg> {
        <GLWEPlaintext<BE::BufMut<'a>, BE::ZnxWord, Rg> as GLWEPlaintextReborrowBackendMut<BE, Rg>>::reborrow_backend_mut(
            &mut self.inner.inner,
        )
    }

    fn set_canonical(&mut self, _canonical: bool) {}

    fn set_noise(&mut self, _metadata: Option<poulpy_core::ComponentNoise>) {}

    fn set_statement(&mut self, _: Option<poulpy_core::layouts::Statement>) {}
}

impl<D: Data, W: ZnxWord, Rg: Ring> Deref for CKKSPlaintext<D, W, Rg> {
    type Target = GLWEPlaintext<D, W, Rg>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> DerefMut for CKKSPlaintext<D, W, Rg> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> LWEInfos for CKKSPlaintext<D, W, Rg> {
    fn base2k(&self) -> Base2K {
        self.inner.base2k()
    }

    fn max_size(&self) -> usize {
        self.inner.max_size()
    }

    fn n(&self) -> Degree {
        self.inner.n()
    }

    fn k(&self) -> TorusPrecision {
        self.inner.k()
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> IntPolyInfos for CKKSPlaintext<D, W, Rg> {
    fn encoded_k(&self) -> TorusPrecision {
        self.inner.encoded_k()
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWEInfos for CKKSPlaintext<D, W, Rg> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetK for CKKSPlaintext<D, W, Rg> {
    fn set_k(&mut self, k: TorusPrecision) {
        SetK::set_k(&mut self.inner, k);
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetBSGSMeta for CKKSPlaintext<D, W, Rg> {
    fn set_bsgs_log_budget(&mut self, log_budget: usize) {
        SetCKKSInfos::set_log_budget(self, log_budget);
    }
    fn set_bsgs_log_delta(&mut self, log_delta: usize) {
        SetCKKSInfos::set_log_delta(self, log_delta);
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetBase2k for CKKSPlaintext<D, W, Rg> {
    fn set_base2k(&mut self, base2k: Base2K) {
        self.inner.set_base2k(base2k);
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Display for CKKSPlaintext<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWEPlaintextInfos for CKKSPlaintext<D, W, Rg> {
    fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
        self.inner.plaintext_meta()
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> CKKSInfos for CKKSPlaintext<D, W, Rg> {}

impl<D: Data, W: ZnxWord, Rg: Ring> SetGLWEPlaintextInfos for CKKSPlaintext<D, W, Rg> {
    fn set_plaintext_meta(&mut self, meta: Option<GLWEPlaintextMeta>) {
        self.inner.set_plaintext_meta(meta)
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> BSGSMeta for CKKSPlaintext<D, W, Rg> {
    fn bsgs_log_budget(&self) -> usize {
        CKKSInfos::log_budget(self)
    }
    fn bsgs_log_delta(&self) -> usize {
        CKKSInfos::log_delta(self)
    }
}

pub trait CKKSPlaintextVecHostCodec<F: CKKSScalar>: CKKSInfos {
    /// Quantizes one value per coefficient of the plaintext, with shaped rounding on a replicated layout.
    fn encode_host_floats(&mut self, coeffs: &[F]) -> Result<()>;

    /// Inverse of [`Self::encode_host_floats`].
    fn decode_host_floats(&self, coeffs: &mut [F]) -> Result<()>;
}

/// Validates one coefficient per coefficient of a degree-`n` plaintext.
fn check_coefficient_count<F>(coeffs: &[F], n: usize) -> Result<()> {
    anyhow::ensure!(
        coeffs.len() == n,
        "coefficient count {} must equal the plaintext degree {n}",
        coeffs.len()
    );
    Ok(())
}

/// Quantizes `coeffs`, one per coefficient, into the plaintext, a shaping refusal, or a coefficient past its limbs,
/// under `op`.
pub(crate) fn quantize_into_plaintext<F, D, Rg: Ring>(
    op: &'static str,
    pt: &mut CKKSPlaintext<D, i64, Rg>,
    coeffs: &[F],
) -> Result<()>
where
    F: CKKSScalar,
    D: HostDataMut + HostDataRef,
{
    let (base2k, k) = (pt.base2k().as_usize(), pt.encoded_k().as_usize());
    let (layout, log_delta, log_budget) = (pt.slot_layout(), pt.log_delta(), pt.log_budget());
    quantize_coeffs_into(op, pt.data_mut(), base2k, k, layout, log_delta, log_budget, coeffs)
}

/// SHIP's selectors share the host codec. Keep its conversion and carries in
/// two KiB of stack space that is erased even when a backend unwinds.
const QUANTIZATION_BLOCK: usize = 64;

struct QuantizationBlock {
    values: [i128; QUANTIZATION_BLOCK],
    carry: [i64; QUANTIZATION_BLOCK],
    limb: [i64; QUANTIZATION_BLOCK],
}

impl Drop for QuantizationBlock {
    fn drop(&mut self) {
        wipe_bytes(bytemuck::cast_slice_mut(&mut self.values));
        wipe_bytes(bytemuck::cast_slice_mut(&mut self.carry));
        wipe_bytes(bytemuck::cast_slice_mut(&mut self.limb));
    }
}

/// Largest number of magnitude bits of the signed integer codec.
pub(crate) const MAX_DECODE_BITS: usize = i128::BITS as usize - 1;

/// Integer conversion shared by ordinary plaintexts, the checked encoder and private selector preflight.
pub(crate) fn quantize_coefficient<F: CKKSScalar>(x: F, log_delta: usize, k: usize) -> Option<i128> {
    if k <= 63 {
        x.ckks_quantize_i64(log_delta).map(i128::from)
    } else {
        x.ckks_quantize(log_delta)
    }
}

/// Quantizes `coeffs`, one per coefficient, at scale `2^log_delta` into the `k` bits of radix `base2k` of `data`, with
/// shaped rounding on a replicated `layout`; a shaping refusal, or a coefficient past the limbs, under `op`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_coeffs_into<F, D, Rg: Ring>(
    op: &'static str,
    data: &mut VecZnx<D, i64, Rg>,
    base2k: usize,
    k: usize,
    layout: SlotLayout,
    log_delta: usize,
    log_budget: usize,
    coeffs: &[F],
) -> Result<()>
where
    F: CKKSScalar,
    D: HostDataMut,
{
    // The encoding scale (`log_delta`) is decoupled from `F`'s mantissa width: a
    // scale wider than the float's precision is allowed, it simply yields values
    // accurate only to `F`'s mantissa. The integer-width checks below are the real
    // correctness guards (the quantized value must fit i64/i128).
    if let SlotLayout::Replicated(layout) = layout {
        return crate::shaping::shaped_encode_into(op, data, base2k, k, coeffs, &layout, log_delta, log_budget);
    }
    let precision = log_delta
        .checked_add(log_budget)
        .context("CKKS plaintext precision overflow")?;
    let quantize = |x| quantize_coefficient(x, log_delta, precision);
    // Scaling and rounding are monotone. Check the finite range before writing
    // any limb without allocating or quantizing the whole input twice.
    let bounds = coeffs.iter().try_fold((F::zero(), F::zero()), |(lo, hi), &x| {
        x.is_finite()
            .then_some((if x < lo { x } else { lo }, if x > hi { x } else { hi }))
    });
    let extremes = bounds
        .and_then(|(lo, hi)| Some([quantize(lo)?, quantize(hi)?]))
        .with_context(|| {
            let index = coeffs
                .iter()
                .position(|&x| quantize(x).is_none())
                .expect("unrepresentable coefficient");
            let integer = if precision <= 63 { "i64" } else { "i128" };
            format!("CKKS coefficient {index} is not representable as an {integer} at scale 2^{log_delta}")
        })?;
    ensure_coefficients_fit(op, base2k, k, extremes)?;
    let size = k.div_ceil(base2k);
    ensure!(
        data.cols() > 0 && data.size() >= size && data.n() == coeffs.len(),
        "invalid CKKS coefficient storage"
    );
    let mut block = QuantizationBlock {
        values: [0; QUANTIZATION_BLOCK],
        carry: [0; QUANTIZATION_BLOCK],
        limb: [0; QUANTIZATION_BLOCK],
    };
    for (index, chunk) in coeffs.chunks(QUANTIZATION_BLOCK).enumerate() {
        let start = index * QUANTIZATION_BLOCK;
        let len = chunk.len();
        let emit = |j, digits: &[i64]| data.at_mut(0, j)[start..start + len].copy_from_slice(digits);
        let carry = &mut block.carry[..len];
        let limb = &mut block.limb[..len];
        if precision <= 63 {
            for (dst, &x) in limb.iter_mut().zip(chunk) {
                *dst = x
                    .ckks_quantize_i64(log_delta)
                    .expect("coefficient range checked before encoding");
            }
            encode_i64_by_limb(base2k, k, limb, carry, emit);
        } else {
            let values = &mut block.values[..len];
            for (dst, &x) in values.iter_mut().zip(chunk) {
                *dst = x.ckks_quantize(log_delta).expect("coefficient range checked before encoding");
            }
            encode_i128_by_limb(base2k, k, values, carry, limb, emit);
        }
    }
    for j in size..data.size() {
        data.at_mut(0, j).fill(0);
    }
    Ok(())
}

/// Dequantizes the first `coeffs.len()` coefficients of the `k` bits of radix `base2k` of `data` at scale
/// `2^log_delta`, inverse of [`quantize_coeffs_into`].
pub(crate) fn dequantize_coeffs_from<F, D, Rg: Ring>(
    data: &VecZnx<D, i64, Rg>,
    base2k: usize,
    k: usize,
    log_delta: usize,
    log_budget: usize,
    coeffs: &mut [F],
) -> Result<()>
where
    F: CKKSScalar,
    D: HostDataRef,
{
    anyhow::ensure!(
        log_delta + log_budget <= MAX_DECODE_BITS,
        "CKKS host decoding supports at most {MAX_DECODE_BITS} torus bits, got {}",
        log_delta + log_budget,
    );
    if log_delta + log_budget <= 63 {
        let mut values = super::encoding_buffer::HostStage(vec![0i64; coeffs.len()]);
        data.decode_vec_i64(base2k, 0, k, &mut values.0);
        for (c, &i) in coeffs.iter_mut().zip(values.0.iter()) {
            *c = F::ckks_dequantize(i as i128, log_delta);
        }
    } else {
        let mut values = super::encoding_buffer::HostStage(vec![0i128; coeffs.len()]);
        data.decode_vec_i128(base2k, 0, k, &mut values.0);
        for (c, &i) in coeffs.iter_mut().zip(values.0.iter()) {
            *c = F::ckks_dequantize(i, log_delta);
        }
    }
    Ok(())
}

impl<F: CKKSScalar, D: HostDataMut + HostDataRef, Rg: Ring> CKKSPlaintextVecHostCodec<F> for CKKSPlaintext<D, i64, Rg> {
    fn encode_host_floats(&mut self, coeffs: &[F]) -> Result<()> {
        check_coefficient_count(coeffs, self.n().as_usize())?;
        quantize_into_plaintext("encode_host_floats", self, coeffs)
    }

    fn decode_host_floats(&self, coeffs: &mut [F]) -> Result<()> {
        check_coefficient_count(coeffs, self.n().as_usize())?;
        let (base2k, k) = (self.base2k().as_usize(), self.encoded_k().as_usize());
        dequantize_coeffs_from(self.data(), base2k, k, self.log_delta(), self.log_budget(), coeffs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CKKSModuleInfos;
    use crate::layouts::CKKSPlaintextAlloc;
    use crate::{Scale, SlotLayout, SlotsKind};
    use poulpy_hal::layouts::{HostBytesBackend, Module, Standard, ZnxView};

    #[test]
    fn full_slot_quantization_matches_integer_codec_and_refuses_before_writing() {
        let module = Module::<HostBytesBackend>::new(256);
        let n = 2 * QUANTIZATION_BLOCK + 3;
        for (base2k, k, log_delta) in [(19usize, 57usize, 43usize), (19, 76, 68), (52, 520, 126)] {
            let alloc = || module.ckks_plaintext_alloc::<Standard>(n.into(), base2k.into(), (k + base2k).into());
            let mut actual = alloc();
            let mut expected = alloc();
            let values: Vec<_> = (0..n).map(|i| (i % 19) as i128 - 9).collect();
            let mut coeffs: Vec<_> = values.iter().map(|&x| x as f64 / 16.0).collect();
            if k <= 63 {
                let scaled: Vec<_> = values.iter().map(|&x| (x as i64) << (log_delta - 4)).collect();
                expected.data_mut().encode_vec_i64(base2k, 0, k, &scaled);
            } else {
                let scaled: Vec<_> = values.iter().map(|&x| x << (log_delta - 4)).collect();
                expected.data_mut().encode_vec_i128(base2k, 0, k, &scaled);
            }
            for j in 0..actual.data().size() {
                actual.data_mut().at_mut(0, j).fill(123);
            }
            for invalid in [
                None,
                Some(f64::NAN),
                Some(f64::INFINITY),
                Some(f64::NEG_INFINITY),
                Some(f64::MAX),
            ] {
                if let Some(value) = invalid {
                    coeffs.fill(0.0);
                    coeffs[n - 1] = value;
                }
                let result = quantize_coeffs_into(
                    "test",
                    actual.data_mut(),
                    base2k,
                    k,
                    SlotLayout::Full,
                    log_delta,
                    k - log_delta,
                    &coeffs,
                );
                assert_eq!(result.is_err(), invalid.is_some());
                for j in 0..actual.data().size() {
                    assert_eq!(actual.data().at(0, j), expected.data().at(0, j));
                }
            }
        }
    }

    #[test]
    fn plaintext_alloc_from_slots_takes_twice_the_slots() {
        let module = Module::<HostBytesBackend>::new(64);
        let (base2k, k) = (Base2K(12), TorusPrecision(24));
        assert_eq!(
            module
                .ckks_plaintext_alloc_from_slots::<Standard>(8, base2k, k)
                .n()
                .as_usize(),
            16
        );
        assert_eq!(
            module
                .ckks_plaintext_alloc_from_slots::<Standard>(module.ckks_max_slots::<Standard>(), base2k, k)
                .n()
                .as_usize(),
            64
        );
    }

    #[test]
    fn plaintext_coeff_pack_allocates_requested_degree() {
        let module = Module::<HostBytesBackend>::new(16);
        let prec = GLWEPlaintextMeta {
            scale: Scale::Log(40),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        };
        let base2k: Base2K = 52usize.into();

        let mut pt = module.ckks_plaintext_alloc::<Standard>(3usize.into(), base2k, (12usize + 40).into());
        pt.set_meta(prec);

        assert_eq!(pt.n().as_usize(), 3);
        assert_eq!(pt.base2k(), base2k);
        assert_eq!(pt.meta(), prec);
        assert!(pt.k() <= pt.max_k());
    }
}
