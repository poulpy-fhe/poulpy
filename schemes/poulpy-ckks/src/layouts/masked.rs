//! Polynomial constants, each on its own plaintext.

use anyhow::{Context, Result};
use poulpy_core::layouts::{Base2K, Degree, GLWEPlaintextInfos, GLWEPlaintextMeta, GetDegree, LWEInfos, TorusPrecision};
use poulpy_hal::layouts::{Backend, HostBytesBackend, Module, Ring, ScratchArena};

use crate::api::EncodingHostRole;

use crate::{
    CKKSCompositionError, CKKSError, CKKSModuleInfos, CoeffsMeta, ReplicatedLayout, SetCKKSInfos, SlotLayout, SlotsKind,
    api::{CKKSEncodingOps, CKKSEncodingScalar},
    encoding::linear_transformation::period_degree,
    shaping::{conjugate_invariant, masked_constant},
};

use super::{CKKSPlaintextAlloc, CKKSPlaintextOwned, CKKSScalar, plaintext::quantize_into_plaintext};

/// A zero plaintext of degree `degree` for a constant of coefficients `coeffs`, labelled `meta`: at `coeff_meta.k`,
/// which must hold the scale, or under [`CoeffsMeta::fewest_limbs`] at the fewest limbs that hold `coeffs`.
fn constant_alloc<B, F, Rg: Ring>(
    module: &Module<B>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    meta: GLWEPlaintextMeta,
    degree: Degree,
    coeffs: &[F],
) -> Result<CKKSPlaintextOwned<B, Rg>>
where
    B: Backend,
    Module<B>: CKKSPlaintextAlloc<B>,
    F: CKKSScalar,
{
    coeff_meta.ensure_holds_scale(base2k)?;
    let k = if coeff_meta.measures(base2k.as_usize()) {
        let widest = coeffs.iter().fold(F::zero(), |widest, v| widest.max(v.abs()));
        coeff_meta.k.min(smallest_k(base2k, coeff_meta.log_delta(), widest)?)
    } else {
        coeff_meta.k
    };
    let mut pt = module.ckks_plaintext_alloc(degree, base2k, k);
    pt.set_meta(meta);
    Ok(pt)
}

/// The `k` of the fewest limbs of `2^base2k` that hold a coefficient of magnitude `widest` quantized at `2^log_delta`.
fn smallest_k<F: CKKSScalar>(base2k: Base2K, log_delta: usize, widest: F) -> Result<TorusPrecision> {
    // Quantization is odd and monotone: the widest coefficient is the one of the largest magnitude.
    let quantized = widest
        .ckks_quantize(log_delta)
        .context("a coefficient is not representable at its scale")?;
    let limbs = base2k.fewest_limbs(quantized);
    Ok(((limbs * base2k.as_usize()) as u32).into())
}

/// The degree of a constant of `slot_layout`: 1 on the full layout, the degree of the period of `π_S` on a replicated
/// one.
pub(crate) fn constant_degree<M: CKKSModuleInfos + GetDegree, Rg: Ring>(module: &M, slot_layout: SlotLayout) -> usize {
    match slot_layout {
        SlotLayout::Replicated(layout) => period_degree::<_, Rg>(module, 1 << layout.log_r()).as_usize(),
        SlotLayout::Full => 1,
    }
}

/// Each of `values` on its own plaintext of `module`, in the slot layout of `coeff_meta`, at the degree of the period
/// of `π_S`: 1 on the full layout, written by `encode`.
fn encode_constants<B, F, Rg: Ring>(
    module: &Module<B>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    values: &[F],
    mut encode: impl FnMut(&mut CKKSPlaintextOwned<B, Rg>, F) -> Result<()>,
) -> Result<Vec<CKKSPlaintextOwned<B, Rg>>>
where
    B: Backend,
    Module<B>: CKKSPlaintextAlloc<B> + GetDegree + CKKSModuleInfos,
    F: CKKSScalar,
{
    // A period past the ring is capped at it, which `encode` refuses.
    let degree = constant_degree::<_, Rg>(module, coeff_meta.meta.slot_layout);
    let meta = GLWEPlaintextMeta {
        slots: SlotsKind::Real,
        ..coeff_meta.meta
    };
    values
        .iter()
        .map(|&value| {
            let mut pt = constant_alloc(module, base2k, coeff_meta, meta, degree.into(), &[value])?;
            encode(&mut pt, value)?;
            Ok(pt)
        })
        .collect()
}

/// Encodes `values` as constants of the slot layout of `coeff_meta`.
pub(crate) fn encode_masked_constants<BE, F, Rg: Ring>(
    module: &Module<BE>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    values: &[F],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<Vec<CKKSPlaintextOwned<BE, Rg>>>
where
    BE: Backend,
    Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F, Rg> + GetDegree + CKKSModuleInfos,
    F: CKKSEncodingScalar,
{
    encode_constants(module, base2k, coeff_meta, values, |pt, value| {
        Ok(module.ckks_encode_masked_constant_host_with_role(
            pt,
            value,
            F::zero(),
            poulpy_hal::layouts::EncodedRole::Constant,
            scratch,
        )?)
    })
}

/// [`encode_masked_constants`] on the host module, through the host codec.
pub(crate) fn encode_host_constants<F: CKKSScalar, Rg: Ring>(
    op: &'static str,
    module: &Module<HostBytesBackend>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    values: &[F],
) -> Result<Vec<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
    encode_constants(module, base2k, coeff_meta, values, |pt, value| {
        let n = pt.n().as_usize();
        let coeff = masked_constant::<F, Rg>(op, pt.slot_layout(), n, value, F::zero())?;
        quantize_into_plaintext(op, pt, &(0..n).map(coeff).collect::<Vec<_>>())
    })
}

/// The degree of a complex constant of `slot_layout`: that of a real one, raised on the full layout of the standard ring
/// to 2, the smallest holding `i`, for a nonzero imaginary part only.
fn complex_constant_degree<M: CKKSModuleInfos + GetDegree, Rg: Ring>(module: &M, slot_layout: SlotLayout, real: bool) -> usize {
    let degree = constant_degree::<_, Rg>(module, slot_layout);
    if real || conjugate_invariant::<Rg>() {
        degree
    } else {
        degree.max(2)
    }
}

/// Each `re[j] + i·im[j]` on its own plaintext of `module`, in the slot layout of `coeff_meta`, at the degree of
/// [`complex_constant_degree`], that of a real constant for a zero `im[j]`, labelled `Complex` for a nonzero `im[j]`,
/// written by `encode`. `InvalidOperand` under
/// `op` for a nonzero imaginary part on the conjugate-invariant ring, before any encoding.
fn encode_complex_constants<B, F, Rg: Ring>(
    op: &'static str,
    module: &Module<B>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    re: &[F],
    im: &[F],
    mut encode: impl FnMut(&mut CKKSPlaintextOwned<B, Rg>, F, F) -> Result<()>,
) -> Result<Vec<CKKSPlaintextOwned<B, Rg>>>
where
    B: Backend,
    Module<B>: CKKSPlaintextAlloc<B> + GetDegree + CKKSModuleInfos,
    F: CKKSScalar,
{
    if conjugate_invariant::<Rg>() && im.iter().any(|&v| v != F::zero()) {
        return Err(refused(op, "the conjugate-invariant ring holds no imaginary part"));
    }
    re.iter()
        .zip(im)
        .map(|(&re, &im)| {
            let degree = complex_constant_degree::<_, Rg>(module, coeff_meta.meta.slot_layout, im == F::zero());
            let meta = GLWEPlaintextMeta {
                slots: if im == F::zero() {
                    SlotsKind::Real
                } else {
                    SlotsKind::Complex
                },
                ..coeff_meta.meta
            };
            let mut pt = constant_alloc(module, base2k, coeff_meta, meta, degree.into(), &[re, im])?;
            encode(&mut pt, re, im)?;
            Ok(pt)
        })
        .collect()
}

/// `InvalidOperand` for `op`.
fn refused(op: &'static str, reason: &str) -> anyhow::Error {
    CKKSError::from(CKKSCompositionError::InvalidOperand {
        op,
        reason: reason.into(),
    })
    .into()
}

/// [`encode_complex_constants`] on the destination backend, through its masked constant encoder.
pub(crate) fn encode_masked_complex_constants<BE, F, Rg: Ring>(
    op: &'static str,
    module: &Module<BE>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    re: &[F],
    im: &[F],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<Vec<CKKSPlaintextOwned<BE, Rg>>>
where
    BE: Backend,
    Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F, Rg> + GetDegree + CKKSModuleInfos,
    F: CKKSEncodingScalar,
{
    encode_complex_constants(op, module, base2k, coeff_meta, re, im, |pt, re, im| {
        Ok(module.ckks_encode_masked_constant_host_with_role(pt, re, im, poulpy_hal::layouts::EncodedRole::Constant, scratch)?)
    })
}

/// [`encode_complex_constants`] on the host module, through the host codec.
pub(crate) fn encode_host_complex_constants<F: CKKSScalar, Rg: Ring>(
    op: &'static str,
    module: &Module<HostBytesBackend>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    re: &[F],
    im: &[F],
) -> Result<Vec<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
    encode_complex_constants(op, module, base2k, coeff_meta, re, im, |pt, re, im| {
        let n = pt.n().as_usize();
        let coeff = masked_constant::<F, Rg>(op, pt.slot_layout(), n, re, im)?;
        quantize_into_plaintext(op, pt, &(0..n).map(coeff).collect::<Vec<_>>())
    })
}

/// Each of `values` as a constant of the slot layout of `coeff_meta`, a plaintext of the host module labelled `Real`:
/// of degree 1 on the full layout, `c·π_S` at the degree of the period of `π_S` on a replicated one, quantized with
/// shaping.
///
/// # Errors
///
/// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for a zero `coeff_meta.k`, before allocating
/// anything, and on a replicated layout for a period past the degree of `module`, a shaping the ring refuses or a
/// `coeff_meta` of 126 bits of scale and budget or more, which leaves no shaping pass within `i128`;
/// [`LimbReallocationShrinksBelowMetadata`](crate::CKKSCompositionError::LimbReallocationShrinksBelowMetadata) for a
/// scale above `coeff_meta.k`, unless the limbs follow the coefficients ([`CoeffsMeta::fewest_limbs`] on the full
/// layout); and an error for a value not representable at the scale of `coeff_meta`, or past the limbs of
/// `coeff_meta.k` ([`PlaintextCoefficientOverflow`](crate::CKKSCompositionError::PlaintextCoefficientOverflow)).
pub fn ckks_encode_host_constants<F: CKKSScalar, Rg: Ring>(
    module: &Module<HostBytesBackend>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    values: &[F],
) -> Result<Vec<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
    const OP: &str = "ckks_encode_host_constants";
    coeff_meta.ensure_width(OP)?;
    encode_host_constants(OP, module, base2k, coeff_meta, values)
}

/// [`encode_masked_constants`] of `coeff_meta` in `layout` with the phase `phases[j]` on the second half of the
/// `2^log_k` values of `layout`: constant `j` is `c_j` on the first half and `c_j·phases[j]` on the second, a plaintext
/// of `2^log_k·R` slots, or `c_j·π_S` when its phase is one.
pub(crate) fn encode_masked_constants_phased<BE, F, Rg: Ring>(
    module: &Module<BE>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    layout: ReplicatedLayout,
    values: &[F],
    phases: &[(F, F)],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<Vec<CKKSPlaintextOwned<BE, Rg>>>
where
    BE: Backend,
    Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F, Rg> + GetDegree + CKKSModuleInfos,
    F: CKKSEncodingScalar,
{
    let half = 1usize << (layout.log_k() - 1);
    let slots = (2 * half) << layout.log_r();
    values
        .iter()
        .zip(phases)
        .map(|(&value, &(re, im))| {
            if re == F::one() && im == F::zero() {
                let masked = encode_masked_constants(module, base2k, coeff_meta, &[value], scratch)?;
                return Ok(masked.into_iter().next().expect("one value, one constant"));
            }
            let mut pt = module.ckks_plaintext_alloc_from_slots(slots, base2k, coeff_meta.k);
            pt.set_meta(GLWEPlaintextMeta {
                slots: SlotsKind::Complex,
                ..coeff_meta.meta
            });
            let re: Vec<F> = (0..2 * half).map(|j| if j < half { value } else { value * re }).collect();
            let im: Vec<F> = (0..2 * half).map(|j| if j < half { F::zero() } else { value * im }).collect();
            module.ckks_encode_slots_host_with_role(
                &mut pt,
                &re,
                &im,
                poulpy_hal::layouts::EncodedRole::Constant,
                &mut scratch.borrow(),
            )?;
            Ok(pt)
        })
        .collect()
}
