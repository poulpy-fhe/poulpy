//! Production helper: build a [`LinearTransformation<CKKSPlaintext>`] from a
//! raw [`ComplexDiagonals`] map.
//!
//! Performs BSGS pre-rotation + giant-step bucketing inside the
//! scheme-agnostic [`ComplexDiagonals::build_transform`] and only does the
//! per-diagonal backend-native encode here. Callers supply *raw* matrix
//! diagonals — `diag_i[j] = M[j][(j+i) mod cols]` — with no manual
//! `rot(diag, -n1·j)` pre-rotation needed.

use anyhow::{Context, Result};
use poulpy_core::layouts::{
    Base2K, Degree, GLWELayout, GLWEPlaintextMeta, GetDegree, LWEInfos, LinearTransformationLayout, LinearTransformationStrategy,
    Rank, TorusPrecision, galois_inverse,
};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena};

use crate::api::CKKSModuleInfos;
use crate::{
    CKKSCompositionError, CKKSLayout, CKKSResult, CoeffsMeta, ReplicatedLayout, SetCKKSInfos, SetGLWEPlaintextInfos, SlotLayout,
    api::{CKKSEncodingHostOps, CKKSEncodingOps, CKKSEncodingScalar, LinearTransformation},
    ckks_ensure, ckks_ensure_operand, ckks_log_delta, fits_limbs,
    layouts::{
        CKKSEncodingBuffer, CKKSLinearTransformationAlloc, CKKSPlaintextOwned, ComplexDiagonals,
        ScratchArenaTakeCKKSEncodingBuffer, copy_reim_host_into_encoding_buffer, download_from_encoding_buffer, slot_coeff_count,
    },
    shaping::ensure_shaped_quantizable,
    znx_automorphism_host,
};

fn validate_compile_inputs<F>(
    op: &'static str,
    full_slots: usize,
    diagonals: &ComplexDiagonals<F>,
    strategy: LinearTransformationStrategy,
) -> CKKSResult<()> {
    let slots = diagonals.re.slots();
    ckks_ensure_operand!(
        op,
        slots == diagonals.im.slots(),
        "complex diagonal maps have different slot counts: real {slots}, imaginary {}",
        diagonals.im.slots(),
    );
    ckks_ensure_operand!(
        op,
        !diagonals.galois().is_empty(),
        "linear transformation must contain at least one diagonal"
    );
    ckks_ensure_operand!(
        op,
        slots <= full_slots && full_slots.is_multiple_of(slots),
        "linear-transformation slot count {slots} must divide the ring's {full_slots} CKKS slots",
    );
    if let LinearTransformationStrategy::Bsgs { giant_step } | LinearTransformationStrategy::BsgsPowersOfTwo { giant_step } =
        strategy
    {
        ckks_ensure_operand!(op, giant_step > 0, "linear-transformation giant step must be non-zero");
    }
    Ok(())
}

/// `InvalidOperand` for `op` when `diagonals` has a nonzero imaginary part but encodes into real slots: at a `meta` of
/// real slots, or into plaintexts of degree `n` on a ring whose degree-`n` plaintexts hold `n` real slots.
fn ensure_complex_fits<M: CKKSModuleInfos, F: CKKSEncodingScalar, Rg: Ring>(
    op: &'static str,
    module: &M,
    meta: GLWEPlaintextMeta,
    n: usize,
    diagonals: &ComplexDiagonals<F>,
) -> CKKSResult<()> {
    let complex = diagonals.im.galois().iter().any(|&galois| {
        diagonals
            .im
            .get(galois)
            .is_some_and(|values| values.iter().any(|value| !value.is_zero()))
    });
    let real_slots = meta.slots.is_real() || module.ckks_slots_of_degree::<Rg>(n) == n;
    ckks_ensure_operand!(
        op,
        !(complex && real_slots),
        "complex linear-transformation diagonals cannot be encoded into real slots"
    );
    Ok(())
}

/// Encodes the complex linear transformation represented by `diagonals` into a
/// [`LinearTransformation<CKKSPlaintext>`] ready for the
/// [`CKKSLinearTransformationOps`](crate::api::CKKSLinearTransformationOps) pipeline.
///
/// Matrix coefficients are generated as host slices, but their slot transform
/// and plaintext mapping are performed by `module`'s CKKS encoding backend.
/// A device backend therefore uploads the slices into its arena and runs its
/// native IFFT and coefficient codec without constructing a host module.
///
/// `strategy` selects the BSGS schedule (`Auto` / `Bsgs { giant_step }` /
/// `Direct`). The resulting transform reports `lt.galois_elements(cyclotomic_order)` so the
/// caller knows which Galois keys to generate.
///
/// `transpose` selects the orientation of the matrix-vector product applied to
/// the encrypted input `a`:
/// - `false`: encode `B` as-is — engine produces `B·a` (matrix on the left).
/// - `true`:  encode `Bᵀ` via [`ComplexDiagonals::transpose`] — engine produces
///   `Bᵀ·a = a·B` (matrix on the right of the row vector `a`).
///
/// A replicated `coeffs_meta.meta.slot_layout` quantizes the diagonals with its shaping, every slot as given: those
/// of giant step `rot` with the shaping polynomial `g(X^(5^(-rot)))`, so that after the giant rotation their
/// quantization error is a multiple of `g`. The diagonals are labelled full, as the ciphertext they multiply.
///
/// The diagonals share one width: the fewest limbs that hold the widest of their quantized coefficients, at most
/// those of `coeffs_meta.k`, which their `k` is lowered to. That width follows the coefficients, not the scale: small
/// slots, or slots spread over a large degree, give coefficients far below `2^log_delta`, and diagonals of a scale
/// above the radix can fit one limb. A transform whose `coeffs_meta.k` selects more than one limb is measured by one
/// more slot transform of each diagonal. A replicated layout keeps the limbs of `coeffs_meta.k`, which hold the
/// headroom of its shaping.
///
/// `scratch` holds [`ckks_linear_transformation_encode_tmp_bytes`] of `diagonals.period()`.
///
/// # Errors
///
/// [`CKKSCompositionError::InvalidOperand`], before anything is allocated or
/// written, for a zero torus width (`coeffs_meta.k = 0`), a radix outside
/// `1..=63`, a malformed diagonal map or BSGS schedule, or a nonzero imaginary
/// part encoded into real slots (`coeffs_meta` of real slots, or the
/// conjugate-invariant ring). Then an error when a diagonal cannot be
/// represented at the requested scale, the backend cannot encode a generated
/// diagonal, or the caller-provided arena is too small, and
/// [`CKKSCompositionError::PlaintextCoefficientOverflow`] for a coefficient past the limbs of `coeffs_meta.k`.
///
/// # Migration
///
/// This compilation helper is now fallible; callers of the previous
/// infallible signature must propagate or otherwise handle its [`Result`].
/// This removes the former panic on malformed layouts and encoding failures.
#[allow(
    clippy::too_many_arguments,
    reason = "linear-transformation compilation needs the encoding layout, matrix, schedule, and arena"
)]
pub fn ckks_linear_transformation_encode_from_diagonals<BE, F, Rg: Ring>(
    module: &Module<BE>,
    base2k: Base2K,
    coeffs_meta: CoeffsMeta,
    diagonals: &ComplexDiagonals<F>,
    strategy: LinearTransformationStrategy,
    transpose: bool,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<LinearTransformation<CKKSPlaintextOwned<BE, Rg>>>
where
    BE: Backend,
    Module<BE>: CKKSLinearTransformationAlloc<BE> + CKKSEncodingOps<BE, F, Rg>,
    F: CKKSEncodingScalar,
{
    encode_from_diagonals_above(module, base2k, coeffs_meta, 0, diagonals, strategy, transpose, scratch)
}

/// [`ckks_linear_transformation_encode_from_diagonals`] with diagonals of at least the limbs of `min_k` bits, when
/// `coeffs_meta.k` selects as many.
#[allow(
    clippy::too_many_arguments,
    reason = "linear-transformation compilation needs the encoding layout, matrix, schedule, and arena"
)]
pub(crate) fn encode_from_diagonals_above<BE, F, Rg: Ring>(
    module: &Module<BE>,
    base2k: Base2K,
    coeffs_meta: CoeffsMeta,
    min_k: usize,
    diagonals: &ComplexDiagonals<F>,
    strategy: LinearTransformationStrategy,
    transpose: bool,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<LinearTransformation<CKKSPlaintextOwned<BE, Rg>>>
where
    BE: Backend,
    Module<BE>: CKKSLinearTransformationAlloc<BE> + CKKSEncodingOps<BE, F, Rg>,
    F: CKKSEncodingScalar,
{
    const OP: &str = "ckks_linear_transformation_encode_from_diagonals";
    coeffs_meta.ensure_width(OP)?;
    if !(1..=63).contains(&base2k.as_usize()) {
        return Err(CKKSCompositionError::InvalidOperand {
            op: OP,
            reason: format!("linear-transformation base2k must be in [1, 63], got {base2k}"),
        }
        .into());
    }
    validate_compile_inputs(OP, module.ckks_max_slots::<Rg>(), diagonals, strategy)?;
    let n = period_degree::<_, Rg>(module, diagonals.period());
    ensure_complex_fits::<_, _, Rg>(OP, module, coeffs_meta.meta, n.as_usize(), diagonals)?;

    let owned_transposed;
    let cd: &ComplexDiagonals<F> = if transpose {
        let mut t = diagonals.clone();
        t.transpose();
        owned_transposed = t;
        &owned_transposed
    } else {
        diagonals
    };
    let layout = LinearTransformationLayout {
        galois: cd.galois(),
        slots: cd.slots(),
        strategy,
    };
    let infos = CKKSLayout {
        glwe_layout: GLWELayout {
            n,
            base2k,
            k: diagonals_k(module, base2k, coeffs_meta, min_k, cd, strategy, scratch)
                .context("cannot measure a linear-transformation diagonal")?,
            rank: Rank(0),
        },
        meta: coeffs_meta.meta,
    };
    let mut lt = module.ckks_linear_transformation_alloc_from_infos(&layout, &infos);
    ckks_linear_transformation_encode_into(module, &mut lt, coeffs_meta.meta, cd, strategy, scratch)
        .context("cannot encode a linear-transformation diagonal")?;
    Ok(lt)
}

/// The `k` the diagonals of `diagonals` are allocated at: `coeffs_meta.k` lowered to the fewest limbs that hold their
/// coefficients and `min_k` bits. One limb, and a replicated layout, whose shaping reads its headroom, are not measured.
fn diagonals_k<BE, F, Rg: Ring>(
    module: &Module<BE>,
    base2k: Base2K,
    coeffs_meta: CoeffsMeta,
    min_k: usize,
    diagonals: &ComplexDiagonals<F>,
    strategy: LinearTransformationStrategy,
    scratch: &mut ScratchArena<'_, BE>,
) -> CKKSResult<TorusPrecision>
where
    BE: Backend,
    Module<BE>: CKKSEncodingOps<BE, F, Rg>,
    F: CKKSEncodingScalar,
{
    let base2k = base2k.as_usize();
    let limbs = coeffs_meta.k.as_usize().div_ceil(base2k);
    if limbs == 1 || coeffs_meta.meta.slot_layout != SlotLayout::Full {
        return Ok(coeffs_meta.k);
    }
    let widest = widest_coefficient(module, coeffs_meta.log_delta(), diagonals, strategy, scratch)?;
    // The digits that hold a magnitude hold its opposite.
    let holding = (1..limbs).find(|&limbs| fits_limbs(widest, base2k, limbs)).unwrap_or(limbs);
    let fewest = holding.max(min_k.div_ceil(base2k)).min(limbs);
    Ok(coeffs_meta.k.min(((fewest * base2k) as u32).into()))
}

/// Magnitude of the widest coefficient the diagonals of `diagonals` quantize to at scale `2^log_delta`.
fn widest_coefficient<BE, F, Rg: Ring>(
    module: &Module<BE>,
    log_delta: usize,
    diagonals: &ComplexDiagonals<F>,
    strategy: LinearTransformationStrategy,
    scratch: &mut ScratchArena<'_, BE>,
) -> CKKSResult<i128>
where
    BE: Backend,
    Module<BE>: CKKSEncodingOps<BE, F, Rg>,
    F: CKKSEncodingScalar,
{
    let len = 2 * diagonals.period();
    let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len);
    ckks_ensure!(
        scratch.available() >= required,
        "CKKS encoding needs {required} scratch bytes, but only {} are available",
        scratch.available()
    );
    let count = slot_coeff_count::<BE, Rg>(module, len);
    let mut largest = F::zero();
    diagonals.build_transform(strategy, |re, im| {
        scratch.scope(|arena| -> CKKSResult<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(len);
            copy_reim_host_into_encoding_buffer::<BE, F, _>(&mut values, re, im)?;
            module.ckks_encoding_buffer_slots_to_coeffs_assign(&mut values)?;
            download_from_encoding_buffer::<BE, F, _>(&values, |i, v| {
                if i < count {
                    largest = largest.max(v.abs());
                }
            });
            Ok(())
        })
    })?;
    // Quantization is odd and monotone: the widest coefficient is the one of the largest magnitude.
    Ok(largest
        .ckks_quantize(log_delta)
        .context("a linear-transformation diagonal is not representable at its scale")?)
}

/// Scratch bytes [`ckks_linear_transformation_encode_into`] and [`ckks_linear_transformation_encode_from_diagonals`]
/// need for a map of period at most `period`: the slot encoding of one diagonal, which fills its plaintext.
pub fn ckks_linear_transformation_encode_tmp_bytes<BE, M, F, Rg: Ring>(module: &M, period: usize) -> usize
where
    BE: Backend,
    M: CKKSModuleInfos + GetDegree + CKKSEncodingHostOps<BE, F, Rg>,
    F: CKKSEncodingScalar,
{
    let slots = module.ckks_slots_of_degree::<Rg>(period_degree::<M, Rg>(module, period).as_usize());
    <M as CKKSEncodingHostOps<BE, F, Rg>>::ckks_encoding_host_tmp_bytes(module, slots)
}

/// Encodes `diagonals` into `res`, allocated by
/// [`CKKSLinearTransformationAlloc::ckks_linear_transformation_alloc_from_infos`] for their layout under `strategy`:
/// every diagonal at `meta`, a replicated layout as in [`ckks_linear_transformation_encode_from_diagonals`], in the
/// schedule's order, each plaintext overwritten, so encoding again into the same transform refills it.
/// `scratch` holds [`ckks_linear_transformation_encode_tmp_bytes`] of the period of `diagonals`.
///
/// # Errors
///
/// [`CKKSCompositionError::InvalidOperand`], before anything is written, for malformed `diagonals` or `strategy`, a
/// schedule of `res` other than the one they give, diagonals of `res` of another degree than the one of
/// `diagonals.period()`, or a nonzero imaginary part encoded into real slots;
/// and on a replicated layout [`CKKSCompositionError::LimbReallocationShrinksBelowMetadata`] for a diagonal narrower
/// than the scale of `meta` and the shaping refusals of the encoder for each diagonal's twisted layout, all before
/// anything is written; then a coefficient not representable at the scale of `meta`, or past the limbs of its diagonal
/// ([`CKKSCompositionError::PlaintextCoefficientOverflow`]), after which the content of `res` is unspecified.
pub fn ckks_linear_transformation_encode_into<BE, M, F, Rg: Ring>(
    module: &M,
    res: &mut LinearTransformation<CKKSPlaintextOwned<BE, Rg>>,
    meta: GLWEPlaintextMeta,
    diagonals: &ComplexDiagonals<F>,
    strategy: LinearTransformationStrategy,
    scratch: &mut ScratchArena<'_, BE>,
) -> CKKSResult<()>
where
    BE: Backend,
    M: CKKSModuleInfos + CKKSEncodingOps<BE, F, Rg>,
    F: CKKSEncodingScalar,
{
    const OP: &str = "ckks_linear_transformation_encode_into";
    validate_compile_inputs(OP, module.ckks_max_slots::<Rg>(), diagonals, strategy)?;
    let plan = LinearTransformationLayout {
        galois: diagonals.galois(),
        slots: diagonals.slots(),
        strategy,
    }
    .index();
    let same_schedule = res.baby_galois == plan.baby_galois
        && res.giant_steps.len() == plan.giant_galois.len()
        && res
            .giant_steps
            .iter()
            .zip(plan.giant_galois.iter().zip(&plan.index))
            .all(|(gs, (&galois, babies))| {
                gs.galois == galois && gs.diagonals.iter().map(|d| d.baby_galois).eq(babies.iter().copied())
            });
    if !same_schedule {
        return Err(CKKSCompositionError::InvalidOperand {
            op: OP,
            reason: "the transform's schedule is not the diagonals'".into(),
        }
        .into());
    }
    let period = diagonals.period();
    let at_period = res
        .giant_steps
        .iter()
        .flat_map(|gs| &gs.diagonals)
        .all(|d| module.ckks_slots_of_degree::<Rg>(d.plaintext.n().as_usize()) == period);
    if !at_period {
        return Err(CKKSCompositionError::InvalidOperand {
            op: OP,
            reason: "the transform's diagonals are not of the degree of the diagonals' period".into(),
        }
        .into());
    }
    if let Some(pt) = res.first_diagonal_plaintext() {
        ensure_complex_fits::<_, _, Rg>(OP, module, meta, pt.n().as_usize(), diagonals)?;
    }
    let labels: Vec<SlotLayout> = res
        .giant_steps
        .iter()
        .map(|gs| match meta.slot_layout {
            SlotLayout::Replicated(layout) => SlotLayout::Replicated(twisted(&layout, galois_inverse(gs.galois))),
            SlotLayout::Full => SlotLayout::Full,
        })
        .collect();
    let log_delta = ckks_log_delta(&meta);
    for (gs, label) in res.giant_steps.iter().zip(&labels) {
        for d in &gs.diagonals {
            if let SlotLayout::Replicated(layout) = label {
                d.plaintext.check_meta(meta)?;
                let (n, k) = (d.plaintext.n().as_usize(), d.plaintext.k().as_usize());
                ensure_shaped_quantizable::<Rg>(OP, layout, n, log_delta, k - log_delta)?;
            }
        }
    }
    let mut targets = res
        .giant_steps
        .iter_mut()
        .zip(labels)
        .flat_map(|(gs, label)| gs.diagonals.iter_mut().map(move |dst| (label, dst)));
    // The builder visits the diagonals in the schedule's order, the one checked above.
    diagonals.build_transform(strategy, |re, im| match targets.next() {
        Some((label, dst)) => encode_diagonal(module, &mut dst.plaintext, meta, label, re, im, scratch),
        None => Ok(()),
    })?;
    Ok(())
}

/// Encodes `re + i im`, one period of a diagonal, into `pt` at `meta`, quantized in `label`: the layout of `meta`,
/// twisted by the giant step of the diagonal on a replicated one.
fn encode_diagonal<BE, M, F, Rg: Ring>(
    module: &M,
    pt: &mut CKKSPlaintextOwned<BE, Rg>,
    meta: GLWEPlaintextMeta,
    label: SlotLayout,
    re: &[F],
    im: &[F],
    scratch: &mut ScratchArena<'_, BE>,
) -> CKKSResult<()>
where
    BE: Backend,
    M: CKKSModuleInfos + CKKSEncodingOps<BE, F, Rg>,
    F: CKKSEncodingScalar,
{
    pt.set_meta(meta);
    pt.set_slot_layout(label);
    module.ckks_encode_all_slots_host_into(pt, re, im, scratch)?;
    // The twisted label only steers the quantization: the map runs on an input labelled full.
    pt.set_slot_layout(SlotLayout::Full);
    Ok(())
}

/// `layout` with the shaping polynomial `U(Y^gal)`, the image of `g` under the
/// automorphism `X ↦ X^gal`: `Y = X^(n/(2R))` maps to `Y^(gal mod 4R)` in
/// `Z[Y]/(Y^(2R) + 1)`.
fn twisted(layout: &ReplicatedLayout, gal: i64) -> ReplicatedLayout {
    let mut buf = [0i16; 2 << ReplicatedLayout::MAX_LOG_R];
    let coeffs = &mut buf[..layout.shaping().len()];
    znx_automorphism_host(gal, layout.shaping(), coeffs);
    ReplicatedLayout::new(layout.log_k() as u8, layout.log_r() as u8, coeffs)
        .expect("an automorphism negates no i16::MIN and keeps U(1) odd")
}

/// The degree of the diagonals of a map of period `period`: `period * N / ckks_max_slots` (`2 * period` on the
/// standard ring, `period` on the invariant ring), capped at the ring degree.
pub(crate) fn period_degree<M: CKKSModuleInfos + GetDegree, Rg: Ring>(module: &M, period: usize) -> Degree {
    assert!(period.is_power_of_two(), "a map's period is a power of two");
    let ring = module.ring_degree().as_usize();
    period
        .checked_mul(ring / module.ckks_max_slots::<Rg>())
        .expect("slot count overflow")
        .min(ring)
        .into()
}

#[cfg(test)]
mod tests {
    use poulpy_core::layouts::Diagonals;

    use super::*;

    #[test]
    fn malformed_diagonal_layout_is_rejected_before_schedule_construction() {
        let refused = |result: CKKSResult<()>, reason: &str| {
            assert_eq!(
                result.unwrap_err().composition(),
                Some(&CKKSCompositionError::InvalidOperand {
                    op: "test",
                    reason: reason.into(),
                })
            );
        };
        let mut re = Diagonals::new(4);
        re.set(poulpy_core::layouts::galois_of_rotation(0), vec![1.0; 4]);
        let mismatched = ComplexDiagonals {
            re,
            im: Diagonals::new(8),
        };
        refused(
            validate_compile_inputs("test", 8, &mismatched, LinearTransformationStrategy::Direct),
            "complex diagonal maps have different slot counts: real 4, imaginary 8",
        );

        let empty = ComplexDiagonals::new(Diagonals::<f64>::new(4), Diagonals::new(4));
        refused(
            validate_compile_inputs("test", 8, &empty, LinearTransformationStrategy::Direct),
            "linear transformation must contain at least one diagonal",
        );

        let mut re = Diagonals::new(4);
        re.set(poulpy_core::layouts::galois_of_rotation(0), vec![1.0; 4]);
        let valid = ComplexDiagonals::new(re, Diagonals::new(4));
        refused(
            validate_compile_inputs("test", 2, &valid, LinearTransformationStrategy::Direct),
            "linear-transformation slot count 4 must divide the ring's 2 CKKS slots",
        );
        for strategy in [
            LinearTransformationStrategy::Bsgs { giant_step: 0 },
            LinearTransformationStrategy::BsgsPowersOfTwo { giant_step: 0 },
        ] {
            refused(
                validate_compile_inputs("test", 8, &valid, strategy),
                "linear-transformation giant step must be non-zero",
            );
        }
    }
}
