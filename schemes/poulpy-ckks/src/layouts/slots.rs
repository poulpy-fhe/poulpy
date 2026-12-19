//! Slot and Galois helpers shared by the derived drivers, the layouts and the reference bodies: the
//! fold rotation schedule, the tiled bit-reversal, the conjugate-rotate Galois element and the unit
//! plaintext of add-one and sub-one.
//!
//! Conjugation-with-rotation (seqPaCo line 8, Galois element `−5^k`) needs no
//! new operation at all: the automorphism appliers use whatever key they are
//! handed, so an automorphism key generated for the signed Galois element
//! `−5^k` applied through
//! [`CKKSConjugateOps`](crate::api::CKKSConjugateOps) performs
//! `conj(rotate(·, k))` in a single keyswitch.

use crate::SlotsKind;
use crate::layouts::CKKSPlaintextOwned;
use crate::layouts::{CKKSPlaintextViewMut, ScratchArenaTakeCKKSPlaintext};
use crate::shaping::MAX_COEFFS;
use crate::{CKKSResult as Result, ckks_ensure_operand};
use crate::{GLWEPlaintextMeta, Scale, SetCKKSInfos, layouts::CKKSPlaintextAlloc};
use crate::{SlotLayout, numerics::CKKSFloat, scalar::Quad, shaping::conjugate_invariant};
use num_traits::{Float, FromPrimitive};
use poulpy_core::layouts::{Base2K, GLWEToBackendMut, IntPolyInfos, TorusPrecision};
#[cfg(feature = "capture")]
use poulpy_hal::layouts::EncodedRole;
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, encode_i128_by_limb, galois_element};

/// The one of `slot_layout` that add-one and sub-one add, allocated: the plaintext their default bodies carve from
/// scratch, for a backend that keeps it, once per module, ring, radix, slot layout and scale. On a full layout it is
/// the monomial `2` at scale `2`, which `log_delta` does not change. On a replicated layout it is the masked one `π_S`
/// at scale `2^log_delta`, one on the data slots and zero on the guards: a plaintext of degree `2R` in
/// `Y = X^(N/(2R))` with coefficients `cos(π·j/(2R))/R`, quantized with shaped rounding, which the
/// conjugate-invariant ring holds by its first `R` coefficients.
///
/// # Errors
///
/// Refuses a radix outside `2..=63`, a degree above the module's, or a shaping or coefficient
/// overflow. Radix two (`base2k = 1`) has only the centered digits `-1` and `0` and cannot
/// encode a positive unit. Refusals carry `ckks_plaintext_one`.
pub fn ckks_plaintext_one<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: Base2K,
    slot_layout: SlotLayout,
    log_delta: usize,
) -> Result<CKKSPlaintextOwned<BE, Rg>>
where
    BE: Backend,
    Module<BE>: CKKSPlaintextAlloc<BE>,
    CKKSPlaintextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + IntPolyInfos,
{
    const OP: &str = "ckks_plaintext_one";
    let mut one = one_coeffs::<Rg>(OP, base2k, slot_layout, log_delta)?;
    ckks_ensure_operand!(
        OP,
        one.n <= module.n(),
        "unit degree {} exceeds the module degree {}",
        one.n,
        module.n()
    );
    let mut pt = module.ckks_plaintext_alloc(one.n.into(), base2k, one.k.into());
    pt.set_meta(one.meta);
    write_one::<BE, _, Rg>(module, &mut pt, base2k, &mut one.data[..one.n]);
    Ok(pt)
}

/// The rotation amounts of a `Pr_{a→b}` fold
/// ([`ckks_slot_product_assign`](crate::oep::CKKSPaCoImpl::ckks_slot_product_assign)), in application
/// order: `a/2, a/4, …, b` (`log(a/b)` entries; empty when `a == b`), also those of a `Tr_{a→b}` fold, which
/// `ckks_inner_sum_assign` applies in the opposite order. Use with
/// [`galois_elements_from_rotations`](poulpy_hal::layouts::galois_elements_from_rotations)
/// to enumerate the automorphism keys a fold requires.
pub(crate) fn fold_rotations(a: usize, b: usize) -> Vec<i64> {
    (0..(a / b).trailing_zeros()).map(|l| (a >> (l + 1)) as i64).collect()
}

/// Reverses the low `log_p` bits of `x`, keeping the higher bits, the tiled
/// permutation `P` of the `BitRevLow` slot-order convention (the paper's
/// extended bit-reversal `Π^{(C/2)}` for `log_p = log(C/2)`). Self-inverse;
/// the identity for `log_p ∈ {0, 1}`. Because it only touches bits below
/// `log_p`, it commutes with every stride that is a multiple of `2^{log_p}`:
/// the fold rotations, the ψ-pairing offset `C`, and the μ/η mask strata.
pub(crate) fn ext_bitrev_low(x: usize, log_p: usize) -> usize {
    let mask = (1usize << log_p) - 1;
    (x & !mask) | poulpy_hal::bit_reverse(x & mask, 1 << log_p)
}

/// Galois element of the fused conjugate-and-rotate-by-`k` automorphism
/// (`X ↦ X^{−5^k}`), in the crate's signed encoding (negative = composed with
/// conjugation). `k = 0` degenerates to plain conjugation (`−1`). The
/// automorphism appliers use whatever key they are handed, so a key generated
/// for this element applied through
/// [`CKKSConjugateOps`](crate::api::CKKSConjugateOps) performs
/// `conj(rotate(·, k))` in a single keyswitch, the ψ-pairing's fast tail.
pub(crate) fn conj_rotate_galois_element(k: i64, cyclotomic_order: i64) -> i64 {
    -galois_element(k, cyclotomic_order)
}

/// Scratch bytes of [`take_one_pt`] for a destination of `res_size` limbs.
pub(crate) fn one_pt_tmp_bytes<BE: Backend>(res_size: usize) -> usize {
    BE::scratch_aligned(BE::vec_znx_bytes_of(MAX_COEFFS, 1, res_size + 1))
}

/// The one of [`one_coeffs`], carved from `scratch`.
pub(crate) fn take_one_pt<'a, BE: Backend + 'a, Rg: Ring>(
    module: &Module<BE>,
    base2k: Base2K,
    mut one: OneCoeffs,
    scratch: ScratchArena<'a, BE>,
) -> (CKKSPlaintextViewMut<'a, BE, Rg>, ScratchArena<'a, BE>) {
    let (mut pt, scratch) = scratch.take_ckks_plaintext_scratch::<_, Rg>(&one.layout(base2k), one.meta);
    write_one::<BE, _, Rg>(module, &mut pt, base2k, &mut one.data[..one.n]);
    (pt, scratch)
}

/// The degree `n`, width `k`, metadata and integer coefficients of the one of a slot layout.
pub(crate) struct OneCoeffs {
    n: usize,
    k: usize,
    meta: GLWEPlaintextMeta,
    data: [i128; MAX_COEFFS],
}

impl OneCoeffs {
    /// The layout of the plaintext [`take_one_pt`] carves at `base2k`.
    pub(crate) fn layout(&self, base2k: Base2K) -> crate::CKKSLayout {
        crate::CKKSLayout {
            glwe_layout: poulpy_core::layouts::GLWELayout {
                n: self.n.into(),
                base2k,
                k: TorusPrecision(self.k as u32),
                rank: 0usize.into(),
            },
            meta: self.meta,
        }
    }
}

/// The coefficients of the one of `slot_layout`. On a full layout it is the monomial `2` at scale `2`, added as a
/// constant. On a replicated layout it is the masked one `π_S` at scale `2^log_delta`: one on the data slots and zero
/// on the guards, a plaintext of degree `2R` in `Y = X^(N/(2R))` with coefficients `cos(π·j/(2R))/R`, quantized with
/// shaped rounding. It is invariant, and the conjugate-invariant ring holds it as a plaintext of degree `R`, its first
/// `R` coefficients. Refusals carry `op`.
pub(crate) fn one_coeffs<Rg: Ring>(
    op: &'static str,
    base2k: Base2K,
    slot_layout: SlotLayout,
    log_delta: usize,
) -> Result<OneCoeffs> {
    let radix = base2k.as_usize();
    ckks_ensure_operand!(op, (2..=63).contains(&radix), "unit base2k must be in [2, 63], got {radix}");
    let mut data = [0i128; MAX_COEFFS];
    match slot_layout {
        SlotLayout::Full => {
            data[0] = 2;
            let meta = GLWEPlaintextMeta {
                scale: Scale::Log(1),
                slots: SlotsKind::Real,
                log_sparsity: 0,
                slot_layout,
            };
            // In base four the centered expansion of 2 is [1, -2].
            let k = if radix == 2 { 3 } else { 1 };
            Ok(OneCoeffs { n: 1, k, meta, data })
        }
        SlotLayout::Replicated(layout) => {
            let r = 1usize << layout.log_r();
            let m = if conjugate_invariant::<Rg>() { r } else { 2 * r };
            let r_inv = Quad::from_usize(r).expect("the period is a small integer").recip();
            let mut coeffs = [Quad::from_usize(0).expect("zero"); MAX_COEFFS];
            for (j, c) in coeffs[..m].iter_mut().enumerate() {
                *c = Quad::ckks_root_of_unity(j as u64, layout.log_r() as u32 + 2).0 * r_inv;
            }
            let (mut low, mut h, mut gh) = ([0i64; MAX_COEFFS], [0i64; MAX_COEFFS], [0i64; MAX_COEFFS]);
            crate::shaping::shaped_quantize_into::<_, Rg>(
                op,
                &coeffs[..m],
                &layout,
                log_delta,
                1,
                &mut data[..m],
                &mut low[..m],
                &mut h[..m],
                &mut gh[..m],
            )?;
            let bits = (log_delta + 1).next_multiple_of(radix);
            super::validation::ensure_coefficients_fit(op, radix, bits, data[..m].iter().copied())?;
            let meta = GLWEPlaintextMeta {
                scale: Scale::Log(log_delta),
                slots: SlotsKind::Real,
                log_sparsity: 0,
                slot_layout,
            };
            Ok(OneCoeffs {
                n: m,
                k: log_delta + 1,
                meta,
                data,
            })
        }
    }
}

/// Writes the integer coefficients `data` into the limbs of `pt`, at its encoded width in base `2^base2k`.
fn write_one<BE, P, Rg: Ring>(_module: &Module<BE>, pt: &mut P, base2k: Base2K, data: &mut [i128])
where
    BE: Backend,
    P: GLWEToBackendMut<BE, Rg> + IntPolyInfos,
{
    let n = data.len();
    let encoded_k = pt.encoded_k().as_usize();
    let (mut carry, mut limb) = ([0i64; MAX_COEFFS], [0i64; MAX_COEFFS]);
    let mut backend = pt.to_backend_mut();
    let shape = backend.data().shape();
    encode_i128_by_limb(
        base2k.as_usize(),
        encoded_k,
        data,
        &mut carry[..n],
        &mut limb[..n],
        |j, digits| {
            let offset = shape.scalar_offset(0, j) * size_of::<i64>();
            let mut region = BE::region_mut_ref(backend.data_mut().data_mut(), offset, size_of_val(digits));
            BE::copy_host_to_view(&mut region, bytemuck::cast_slice(digits));
        },
    );
    #[cfg(feature = "capture")]
    BE::declare_encoded(_module, EncodedRole::Constant, base2k.as_usize(), backend.data_mut(), 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_rotation_schedules() {
        assert_eq!(fold_rotations(64, 8), vec![32, 16, 8]);
        assert_eq!(fold_rotations(128, 64), vec![64]);
        assert_eq!(fold_rotations(16, 16), Vec::<i64>::new());
    }
}
