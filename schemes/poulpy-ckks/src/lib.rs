#![feature(f128)]
#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]
#![deny(rustdoc::broken_intra_doc_links)]
//! # poulpy-ckks
//!
//! Backend-agnostic implementation of the CKKS (Cheon-Kim-Kim-Song)
//! homomorphic encryption scheme, built from `poulpy-core` and `poulpy-hal`.
//!
//! Public calls dispatch through explicit backend [`oep`] contracts. Public
//! [`reference`](mod@crate::reference) algorithms compose lower-layer operations;
//! simple CKKS compositions are crate-private derived defaults on the contracts.
//! A backend may replace a method while reusing the reference for other members
//! of its family. Replacements must compute the same circuit and pass parity
//! against a caller-selected validated implementation. Validation is transitive
//! for the operations and parameter ranges covered by those tests.
//!
//! The crate uses a bivariate polynomial representation over the Torus
//! (base-`2^{base2k}` digits) instead of the RNS representation used by
//! most other CKKS libraries. Public precision management is exposed through
//! the wrapped GLWE's [`GLWEPlaintextMeta`]:
//!
//! - `scale`: [`Scale::Log`] of the encoded plaintext scaling factor, `log_delta`
//! - `log_sparsity`: base-2 logarithm of the slot replication
//!
//! Remaining homomorphic headroom, `log_budget`, is derived from the wrapped
//! ciphertext or plaintext width as `k() - log_delta`; it is not stored in
//! [`GLWEPlaintextMeta`].
//!
//! [`GLWEPlaintextMeta`] also records the [`SlotsKind`] of a value: whether its slots are
//! known to be real, or may carry an imaginary part. Operations compose that
//! claim, keeping `Real` only when every operand is real, so a caller can state
//! it once at encoding time and have the pipelines specialize on it.
//!
//! Together they define the semantic torus width of a value:
//! `k() = log_delta + log_budget`.
//! Storage is rounded up to the next multiple of `base2k`, so the allocated
//! capacity `max_k()` may exceed the effective width `k()`. Arithmetic APIs
//! update this metadata for you; buffers always stay at their allocated
//! width, and allocating a destination at exactly the `k` you want is how
//! results are narrowed.
//!
//! A plaintext holds integers, the coefficients its values quantize to: its
//! limbs take the bits of those coefficients, not those of its scale. One of
//! small coefficients may be allocated at a `k` below its `log_delta`, where
//! its `log_budget` reads zero, an encoding refusing a coefficient the limbs do
//! not hold. An encoder that allocates its operands from a [`CoeffsMeta`] takes
//! such a `k` under [`CoeffsMeta::fewest_limbs`], and
//! [`layouts::ComplexDiagonals::smallest_k`] gives it, from their entries, for
//! the diagonals of a transform allocated before its values.
//!
//! Linear operations (additions, subtractions, plaintext additions, doubling,
//! negation, copies, multiplication by `±i`) do not normalize. Additions,
//! subtractions and doubling clear the wrapped GLWE's canonical flag, the others
//! keep their operand's, and the next operation that reads the digits through a
//! DFT (products, rotations, conjugation, keyswitching, decryption) normalizes a
//! flag-clear operand first. A value several such operations read is best
//! normalized once with `glwe_normalize_assign`, and serializing requires a
//! normalized ciphertext. `ckks_dot_product` relinearizes once into a canonical
//! sum, or, on its per-pair route, accumulates every term, the next DFT that reads
//! the sum normalizing it; `ckks_add_many` normalizes its sum in
//! place after every `normalize_after` additions the caller asks for, which
//! poulpy-core's `max_lazy_terms` sizes, and `ckks_inner_sum` and
//! `ckks_replicate` leave their sum canonical, as poulpy-core's trace does.
//! Each lazy addition can grow the digits by one bit at worst, but independent
//! signed digits grow like an Irwin–Hall sum, and a sum must stay within the
//! normalizer's domain `[-2^62, 2^62]`: `max_lazy_terms` counts the canonical
//! digits that keep it there, 3907 at radix 54 over `2^16 * 2 * 20`
//! coefficients, and the caller keeps its other sums within it. Where its
//! pairs share layouts and `ckks_mul_into` takes its one-pass product, on rank 1,
//! `ckks_dot_product` and `ckks_dot_product_prepared` add their products in
//! the transform domain instead, and the radix must hold them, as they state.
//!
//! ## Modules
//!
//! | Module | Role |
//! |--------|------|
//! | [`approximation`] | Reusable minimax fitting, precision/depth selection, composite sign generation, and prepared interval-mapped polynomial evaluation |
//! | [`encoding`] / [`reference::encoding`] | Canonical slot ordering, quantization, and PaCo/SHIP embeddings, with explicit host reference helpers |
//! | [`layouts`] | CKKS ciphertext/plaintext wrappers and metadata-aware allocation helpers |
//! | [`presets`] | Ready-to-use parameter sets |
//! | [`shaping`] | Shaping polynomials of the replicated slot layout: profiles, inverses, and optimal units |
//! | [`api`] | The public op traits: leveled arithmetic (add, sub, mul, neg, rotate, conjugate), encryption, decryption, rescale, and scratch sizing |
//! | [`api::CKKSBootstrappingOps`] | API composition of encapsulated ModUp, DFT, and EvalMod; parameterized by [`layouts::BootstrappingPlan`] |
//! | [`api::CKKSPaCoOps`] | PaCo bootstrapping without ModUp or EvalMod; parameterized by [`layouts::PaCoPlan`] and a compiled [`layouts::PaCoContext`] |

use poulpy_core::layouts::{
    Base2K, Degree, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, LWEInfos, Rank, SetK, TorusPrecision,
};
pub use poulpy_core::layouts::{
    GLWEPlaintextInfos, GLWEPlaintextMeta, ReplicatedLayout, Scale, SetGLWEPlaintextInfos, SlotLayout, SlotsKind,
};
use poulpy_hal::layouts::CyclotomicOrder;
use poulpy_hal::layouts::Module;
use poulpy_hal::layouts::galois_element;
use poulpy_hal::layouts::{Backend, Ring, Standard};
use std::ops::Neg;

pub mod api;
pub mod approximation;
#[cfg(feature = "capture")]
mod capture;
pub(crate) mod cosine;
mod delegates;
pub mod reference;

pub mod encoding;
mod error;
mod eval_lut;
pub mod layouts;
pub mod numerics;
#[cfg(test)]
mod test_prng;
/// One-stop imports for the common CKKS path.
///
/// `use poulpy_ckks::prelude::*;` brings in the op traits (add/sub/mul/…,
/// encrypt/decrypt, scratch sizing), the ciphertext/plaintext containers with
/// their allocation helpers, and the metadata types: everything the
/// encode → encrypt → evaluate → decrypt → decode loop needs from this crate.
/// Key material and the `Module`/scratch machinery come from `poulpy-core` and
/// `poulpy-hal`.
pub mod prelude {
    pub use crate::api::{
        CKKSAddOps, CKKSAllOpsTmpBytes, CKKSApproximationOps, CKKSConjugateOps, CKKSCopyOps, CKKSDecryptOps, CKKSEncodingHostOps,
        CKKSEncodingOps, CKKSEncryptOps, CKKSImagOps, CKKSModuleInfos, CKKSMulOps, CKKSNegOps, CKKSPlaintextVecOps, CKKSPow2Ops,
        CKKSRotateOps, CKKSSubOps,
    };
    pub use crate::layouts::{CKKSCiphertext, CKKSCiphertextAlloc, CKKSPlaintext, CKKSPlaintextAlloc, PolynomialApproximation};
    pub use crate::{
        CKKSCompositionError, CKKSError, CKKSInfos, CKKSLayout, CKKSResult, CoeffsMeta, GLWEPlaintextInfos, GLWEPlaintextMeta,
        Quad, ReplicatedLayout, Scale, SetCKKSInfos, SetGLWEPlaintextInfos, SlotLayout, SlotsKind,
    };
    pub use poulpy_core::layouts::SetK;
}
pub mod oep;
pub mod polynomial;
pub mod power_basis;
pub mod presets;
pub mod scalar;
pub mod shaping;
#[cfg(feature = "test-utils")]
#[allow(clippy::disallowed_methods)]
pub mod test_suite;
pub use error::{CKKSCompositionError, CKKSError, CKKSResult};
pub(crate) use error::{
    checked_log_budget_sub, checked_mul_ct_log_budget, checked_mul_pt_log_budget, ckks_bail, ckks_ensure, ckks_ensure_operand,
    ensure_base2k_match, ensure_operand_degrees, ensure_plaintext_alignment, ensure_plaintext_degree_embeds,
    ensure_plaintext_operand, invalid_operand,
};
/// Quad-precision (IEEE 754 binary128) CKKS scalar.
///
/// Always the portable [`scalar::Quad`] newtype over the primitive `f128`, in
/// every configuration. Under the `libquadmath` feature on non-Apple x86_64
/// only its libm-backed math is routed through libquadmath (faster for
/// on-the-fly FFT-table builds); storage, codecs, and exact arithmetic are
/// unchanged, so the type, and its `bytemuck::Pod` encoding, is identical
/// across features.
pub use scalar::Quad;

/// Backend-compatible shared CKKS plaintext storage.
pub trait CKKSPlaintextToBackendRef<BE: Backend, Rg: Ring = Standard>: GLWEToBackendRef<BE, Rg> + GLWEInfos + CKKSInfos {}

impl<BE: Backend, Rg: Ring, T: GLWEToBackendRef<BE, Rg> + GLWEInfos + CKKSInfos> CKKSPlaintextToBackendRef<BE, Rg> for T {}

/// Backend-compatible mutable CKKS plaintext storage.
///
/// Implemented by owned plaintexts and scratch-backed plaintext views alike.
pub trait CKKSPlaintextToBackendMut<BE: Backend, Rg: Ring = Standard>:
    CKKSPlaintextToBackendRef<BE, Rg> + GLWEToBackendMut<BE, Rg>
{
}

impl<BE: Backend, T, Rg: Ring> CKKSPlaintextToBackendMut<BE, Rg> for T where
    T: CKKSPlaintextToBackendRef<BE, Rg> + GLWEToBackendMut<BE, Rg>
{
}

/// Marker bound for CKKS ciphertext type parameters.
///
/// Combines [`GLWEInfos`] (which already implies [`poulpy_core::layouts::LWEInfos`])
/// with [`CKKSInfos`] to collapse the repeated `GLWEInfos + CKKSInfos` pair found
/// throughout the API into a single, named constraint.
pub trait CKKSCtBounds: GLWEInfos + CKKSInfos {}

impl<T: GLWEInfos + CKKSInfos> CKKSCtBounds for T {}

/// Ring-dependent CKKS slot geometry and automorphism identifiers.
pub trait CKKSModuleInfos {
    /// Maximum number of slots: `N` real slots or `N/2` complex slots.
    fn ckks_max_slots<Rg: Ring>(&self) -> usize;

    /// Slots a plaintext of degree `n` holds: `n / 2` complex slots, or `n` real slots on the invariant ring.
    fn ckks_slots_of_degree<Rg: Ring>(&self, n: usize) -> usize;

    /// Automorphism identifier used by CKKS rotations of operands of the module's degree and their evaluation keys.
    /// `rotation` is reduced modulo [`Self::ckks_max_slots`], so a negative shift rotates backwards. An operand of
    /// degree `n` rotates by the element of the same rotation at the order `Rg::CYCLOTOMIC_ORDER_FACTOR * n`.
    fn ckks_galois_element<Rg: Ring>(&self, rotation: i64) -> i64;
}

/// Slots of a plaintext of degree `n` on the ring `Rg`, [`CKKSModuleInfos::ckks_slots_of_degree`]
/// without a module: `n/2` complex slots on the standard ring and `n` real ones on the
/// conjugate-invariant ring.
pub(crate) fn slots_of_degree<Rg: Ring>(n: usize) -> usize {
    n * Rg::CYCLOTOMIC_ORDER_FACTOR as usize / 4
}

/// The cyclotomic order of the operands of degree `n` that `module` serves, at most its own
/// degree.
pub(crate) fn operand_cyclotomic_order<M: CyclotomicOrder + ?Sized, Rg: Ring>(
    op: &'static str,
    module: &M,
    n: usize,
) -> CKKSResult<i64> {
    ensure_operand_degrees(op, module, [n.into()])?;
    Ok(module.cyclotomic_order::<Rg>() / module.n() as i64 * n as i64)
}

/// The Galois element of a slot rotation by `rotation` on the operands of degree `n` that `module` serves, `rotation`
/// reduced modulo their slot count.
pub(crate) fn operand_rotation_galois_element<M: CyclotomicOrder + ?Sized, Rg: Ring>(
    op: &'static str,
    module: &M,
    n: usize,
    rotation: i64,
) -> CKKSResult<i64> {
    let order = operand_cyclotomic_order::<M, Rg>(op, module, n)?;
    Ok(galois_element(rotation.rem_euclid(order / 4), order))
}

/// Writes `src(X^gal)` in `Z[X]/(X^n + 1)`, `n = src.len()`, into `dst`.
pub(crate) fn znx_automorphism_host<T: Copy + Neg<Output = T>>(gal: i64, src: &[T], dst: &mut [T]) {
    let n = src.len();
    let g = gal.rem_euclid(2 * n as i64) as usize;
    for (i, &c) in src.iter().enumerate() {
        let e = i * g % (2 * n);
        if e < n {
            dst[e] = c;
        } else {
            dst[e - n] = -c;
        }
    }
}

impl<BE: Backend> CKKSModuleInfos for Module<BE> {
    fn ckks_max_slots<Rg: Ring>(&self) -> usize {
        (self.cyclotomic_order::<Rg>() / 4) as usize
    }

    fn ckks_slots_of_degree<Rg: Ring>(&self, n: usize) -> usize {
        slots_of_degree::<Rg>(n)
    }

    fn ckks_galois_element<Rg: Ring>(&self, rotation: i64) -> i64 {
        // 5 has order `max_slots` in the Galois group on both rings.
        galois_element(
            rotation.rem_euclid(self.ckks_max_slots::<Rg>() as i64),
            self.cyclotomic_order::<Rg>(),
        )
    }
}

/// `log_delta` of a CKKS scale.
pub(crate) fn ckks_log_delta(meta: &GLWEPlaintextMeta) -> usize {
    let Scale::Log(log_delta) = meta.scale;
    log_delta
}

/// `meta` one bit coarser: the same torus value read twice as large, with one more bit of budget at the same `k`. A
/// product that counts its doubling in its rescale reads its operands, or its unreduced square, at it.
pub(crate) fn ckks_doubled_meta(meta: GLWEPlaintextMeta) -> GLWEPlaintextMeta {
    GLWEPlaintextMeta {
        scale: Scale::Log(ckks_log_delta(&meta) - 1),
        ..meta
    }
}

/// CKKS reading of the plaintext metadata, implemented by the CKKS containers
/// only: a core GLWE is not a CKKS operand.
///
/// This trait exposes the semantic precision of a value independently from the
/// raw limb storage used by the underlying torus representation. `log_budget` is
/// derived from the container's torus width `k` (from the wrapped GLWE) and
/// `log_delta`, so it is only available on containers, not on a bare [`GLWEPlaintextMeta`].
pub trait CKKSInfos: LWEInfos + GLWEPlaintextInfos {
    /// Returns the plaintext metadata; unset metadata reads as the default.
    fn meta(&self) -> GLWEPlaintextMeta {
        self.plaintext_meta().unwrap_or_default()
    }

    /// Returns the base-2 logarithm of the encoded decimal scaling factor.
    fn log_delta(&self) -> usize {
        ckks_log_delta(&self.meta())
    }

    /// Returns the base-2 logarithm of the remaining homomorphic capacity,
    /// derived from the container's torus width: `k − log_delta`, zero for a
    /// plaintext allocated below its scale.
    fn log_budget(&self) -> usize {
        self.k().as_usize().saturating_sub(self.log_delta())
    }
}

/// Mutable CKKS metadata access, implemented for every [`CKKSInfos`] container
/// that can set its metadata and `k`.
pub trait SetCKKSInfos: CKKSInfos + SetGLWEPlaintextInfos + SetK {
    /// Replaces the plaintext metadata. Does not touch the wrapped GLWE's torus
    /// width `k`, so `log_budget` is re-derived against the (unchanged) `k`. Use
    /// [`Self::set_log_delta`] to relabel the scale while preserving `log_budget`.
    fn set_meta(&mut self, meta: GLWEPlaintextMeta) {
        self.set_plaintext_meta(Some(meta));
    }

    /// Updates only the base-2 logarithm of the encoded scaling factor, preserving
    /// `log_budget` by shifting the torus width `k` accordingly.
    fn set_log_delta(&mut self, log_delta: usize) {
        let log_budget = self.log_budget();
        self.set_scale(Scale::Log(log_delta));
        self.set_k((log_budget + log_delta).into());
    }

    /// Updates only the base-2 logarithm of the remaining homomorphic budget by
    /// setting the torus width `k = log_budget + log_delta`.
    fn set_log_budget(&mut self, log_budget: usize) {
        self.set_k((log_budget + self.log_delta()).into());
    }
}

impl<T: CKKSInfos + SetGLWEPlaintextInfos + SetK + ?Sized> SetCKKSInfos for T {}

/// Allocation / precision spec for a CKKS value.
///
/// Bundles a core [`GLWELayout`], which carries `n`, `base2k`, the torus width
/// `k`, and `rank`, with the [`GLWEPlaintextMeta`]. The
/// budget is derived as `log_budget = k - log_delta`, so `k` lives in the GLWE
/// layout exactly as it does on a wrapped ciphertext/plaintext.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CKKSLayout {
    pub glwe_layout: GLWELayout,
    pub meta: GLWEPlaintextMeta,
}

/// Coefficient metadata for plan-compiled operands: the DFT factor diagonals
/// ([`layouts::DFTPlan`]), the EvalMod polynomial coefficients
/// ([`layouts::EvalModPlan`]), and the BSGS polynomial encoders
/// ([`polynomial::CKKSPolynomialEncode`]).
///
/// The reduced form of a [`CKKSLayout`]: only the torus width `k` the operand
/// plaintexts are allocated with, the [`GLWEPlaintextMeta`] they are stamped with, and whether their limbs follow
/// their coefficients instead of `k`.
/// Plans carry no ring or radix information: `n` follows the module and
/// `base2k` is passed explicitly at compile time, so there is nothing to fill
/// with placeholders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoeffsMeta {
    /// Torus width the operand plaintexts are allocated with, at most under [`Self::fewest_limbs`].
    pub k: TorusPrecision,
    /// Plaintext metadata the operands are stamped with.
    pub meta: GLWEPlaintextMeta,
    /// Allocates each operand at the limbs its values need, at most those of `k`, and lowers its `k` to them: a
    /// plaintext holds integers, of the bits of its coefficients, not of its scale. A constant takes the fewest limbs
    /// that hold the integers it quantizes to, and the diagonals of a linear transformation share the limbs of
    /// [`layouts::ComplexDiagonals::smallest_k`], which their entries give. Only an operand whose `k` selects more than
    /// one limb is lowered. A replicated slot layout, whose shaping reads the headroom above the scale, keeps the
    /// limbs of `k`, and so does an allocation made from a layout before its values: that one takes as `k` the result
    /// of [`layouts::ComplexDiagonals::smallest_k`].
    pub fewest_limbs: bool,
}

impl CoeffsMeta {
    /// Coefficient meta with `k = log_delta + log_budget`, operands at the limbs of `k`.
    pub fn from_delta_budget(log_delta: usize, log_budget: usize) -> Self {
        Self {
            k: (log_delta + log_budget).into(),
            meta: GLWEPlaintextMeta {
                scale: Scale::Log(log_delta),
                slots: SlotsKind::Complex,
                log_sparsity: 0,
                slot_layout: SlotLayout::Full,
            },
            fewest_limbs: false,
        }
    }

    /// This meta with [`Self::fewest_limbs`] set.
    pub fn with_fewest_limbs(self) -> Self {
        Self {
            fewest_limbs: true,
            ..self
        }
    }

    /// Whether the limbs of the operands follow their coefficients: [`Self::fewest_limbs`] on the full layout.
    pub(crate) fn follows_coefficients(&self) -> bool {
        self.fewest_limbs && self.meta.slot_layout == SlotLayout::Full
    }

    /// Whether an encoder measures its operands: their limbs follow their coefficients and `k` selects more than
    /// one limb of `2^base2k`.
    pub(crate) fn measures(&self, base2k: usize) -> bool {
        self.follows_coefficients() && self.k.as_usize() > base2k
    }

    /// [`CKKSCompositionError::LimbReallocationShrinksBelowMetadata`] for a scale above `k` at radix `base2k`, unless
    /// the limbs of the operands follow their coefficients ([`Self::fewest_limbs`] on the full layout): operands of
    /// values the encoder does not measure need the bits of their scale.
    pub(crate) fn ensure_holds_scale(&self, base2k: Base2K) -> Result<(), CKKSCompositionError> {
        let (k, log_delta, base2k) = (self.k.as_usize(), self.log_delta(), base2k.as_usize());
        if self.follows_coefficients() || log_delta <= k {
            return Ok(());
        }
        let requested_limbs = k.div_ceil(base2k);
        Err(CKKSCompositionError::LimbReallocationShrinksBelowMetadata {
            max_k: requested_limbs * base2k,
            log_delta,
            base2k,
            requested_limbs,
        })
    }

    /// The operand encoding scale.
    pub fn log_delta(&self) -> usize {
        ckks_log_delta(&self.meta)
    }

    /// The operand headroom: `k − log_delta` (saturating).
    pub fn log_budget(&self) -> usize {
        usize::from(self.k).saturating_sub(self.log_delta())
    }

    /// `InvalidOperand` for a zero torus width, which every plan encoder rejects before allocating anything: an
    /// operand without a limb would panic in the encoder, after its allocation.
    pub(crate) fn ensure_width(&self, op: &'static str) -> Result<(), CKKSCompositionError> {
        if self.k.as_usize() == 0 {
            return Err(CKKSCompositionError::InvalidOperand {
                op,
                reason: "the operands' torus width, k, is 0".into(),
            });
        }
        Ok(())
    }
}

/// Narrowing conversion: keeps `k` and the [`GLWEPlaintextMeta`], drops the ring/radix
/// fields plans never consume.
impl From<CKKSLayout> for CoeffsMeta {
    fn from(layout: CKKSLayout) -> Self {
        Self {
            k: layout.glwe_layout.k,
            meta: layout.meta,
            fewest_limbs: false,
        }
    }
}

impl LWEInfos for CKKSLayout {
    fn n(&self) -> Degree {
        self.glwe_layout.n()
    }

    fn base2k(&self) -> Base2K {
        self.glwe_layout.base2k()
    }

    fn max_size(&self) -> usize {
        self.glwe_layout.max_size()
    }

    fn k(&self) -> TorusPrecision {
        self.glwe_layout.k()
    }
}

impl GLWEInfos for CKKSLayout {
    fn rank(&self) -> Rank {
        self.glwe_layout.rank()
    }
}

impl GLWEPlaintextInfos for CKKSLayout {
    fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
        Some(self.meta)
    }
}

impl CKKSInfos for CKKSLayout {}

/// Bits a binary add/sub must shift its result down to fit `res`: the excess of
/// the **natural result width**, `min(log_delta) + min(log_budget)`, the meta
/// the operation stamps, over the destination's requested `res.k()`. Using the natural width (rather
/// than `min(a.k, b.k)`, which is `≥` it whenever deltas *and* budgets both
/// differ) charges exactly the budget the narrower destination forces and no
/// more; the larger-delta operand's truncated tail lies below the claimed
/// `min(log_delta)` precision. This mirrors the mul family's
/// `(res_log_budget + res_log_delta).saturating_sub(res_max_k)`.
pub(crate) fn ckks_offset_binary<R, A, B>(res: &R, a: &A, b: &B) -> usize
where
    R: CKKSInfos + ?Sized,
    A: CKKSInfos + ?Sized,
    B: CKKSInfos + ?Sized,
{
    let natural_k = a.log_delta().min(b.log_delta()) + a.log_budget().min(b.log_budget());
    natural_k.saturating_sub(res.k().as_usize())
}

pub(crate) fn ckks_offset_unary<R, A>(res: &R, a: &A) -> usize
where
    R: CKKSInfos + ?Sized,
    A: CKKSInfos + ?Sized,
{
    a.k().as_usize().saturating_sub(res.k().as_usize())
}

pub(crate) fn get_mul_ct_params<R, A, B>(op: &'static str, res: &R, a: &A, b: &B) -> CKKSResult<(usize, usize, usize)>
where
    R: CKKSInfos,
    A: CKKSInfos,
    B: CKKSInfos,
{
    mul_ct_params_raw(
        op,
        res.k().as_usize(),
        a.log_delta(),
        a.k().into(),
        b.log_delta(),
        b.k().into(),
    )
}

/// Scale of a ct × ct product: the smaller operand scale.
pub(crate) fn mul_ct_log_delta(a_log_delta: usize, b_log_delta: usize) -> usize {
    a_log_delta.min(b_log_delta)
}

/// Scale of a ct × pt product: the ciphertext's, the plaintext's being spent as budget.
pub(crate) fn mul_pt_log_delta(a_log_delta: usize) -> usize {
    a_log_delta
}

/// Shared `(log_budget, log_delta, cnv_offset)` rule for ct × ct multiplication,
/// expressed on raw values so the BSGS driver computes bit-identical parameters.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mul_ct_params_raw(
    op: &'static str,
    res_max_k: usize,
    a_log_delta: usize,
    a_k: usize,
    b_log_delta: usize,
    b_k: usize,
) -> CKKSResult<(usize, usize, usize)> {
    let a_log_budget = a_k.saturating_sub(a_log_delta);
    let b_log_budget = b_k.saturating_sub(b_log_delta);

    let res_log_budget = checked_mul_ct_log_budget(op, a_log_budget, b_log_budget, a_log_delta, b_log_delta)?;
    let res_log_delta = mul_ct_log_delta(a_log_delta, b_log_delta);

    let res_offset = (res_log_budget + res_log_delta).saturating_sub(res_max_k);
    // An operand holds its message at `2^-log_budget` on the torus and the
    // convolution returns `a * b * 2^cnv_offset`, so lifting the product from
    // `2^-(a_log_budget + b_log_budget)` to the stamped budget
    // `min(log_budget) - max(log_delta) - res_offset` takes
    // `max(log_budget) + max(log_delta) + res_offset`. That is
    // `max(a_k, b_k) + res_offset` only when the operand with the larger budget
    // also has the larger or equal scale.
    let cnv_offset = a_log_budget.max(b_log_budget) + a_log_delta.max(b_log_delta) + res_offset;

    Ok((
        checked_log_budget_sub(op, res_log_budget, res_offset)?,
        res_log_delta,
        cnv_offset,
    ))
}

pub(crate) fn get_mul_pt_params<R, A, B>(op: &'static str, res: &R, a: &A, b: &B) -> CKKSResult<(usize, usize, usize)>
where
    R: CKKSInfos,
    A: CKKSInfos,
    B: CKKSInfos + IntPolyInfos,
{
    mul_pt_params_raw(
        op,
        res.k().as_usize(),
        a.log_delta(),
        a.log_budget(),
        b.log_delta(),
        b.log_budget(),
        b.encoded_k().as_usize(),
    )
}

/// Shared `(log_budget, log_delta, cnv_offset)` rule for ct × pt multiplication,
/// expressed on raw values so the BSGS driver computes bit-identical parameters.
pub(crate) fn mul_pt_params_raw(
    op: &'static str,
    res_max_k: usize,
    a_log_delta: usize,
    a_log_budget: usize,
    b_log_delta: usize,
    b_log_budget: usize,
    b_max_k: usize,
) -> CKKSResult<(usize, usize, usize)> {
    let res_log_budget = checked_mul_pt_log_budget(op, a_log_budget, b_log_budget, a_log_delta, b_log_delta)?;
    let res_log_delta = mul_pt_log_delta(a_log_delta);
    let res_offset = (res_log_budget + res_log_delta).saturating_sub(res_max_k);
    let cnv_offset = b_max_k + res_offset;

    Ok((
        checked_log_budget_sub(op, res_log_budget, res_offset)?,
        res_log_delta,
        cnv_offset,
    ))
}

/// The operand checks of a product of `a` by the plaintext polynomial `pt` into `res`, in their order: the radix,
/// the degree embedding, then the budget. Returns the product's `(log_budget, log_delta, cnv_offset)`.
pub(crate) fn ckks_mul_pt_checks<R, A, P>(op: &'static str, res: &R, a: &A, pt: &P) -> CKKSResult<(usize, usize, usize)>
where
    R: CKKSInfos,
    A: CKKSInfos,
    P: CKKSInfos + IntPolyInfos,
{
    ensure_base2k_match(op, a.base2k().as_usize(), pt.base2k().as_usize())?;
    ensure_plaintext_degree_embeds(op, a.n().as_usize(), pt.n().as_usize())?;
    get_mul_pt_params(op, res, a, pt)
}

/// Whether a limb-wise unary op can write `src` into `dst` without normalizing.
pub(crate) fn ckks_unary_exact<BE, R, A, Rg: Ring>(res: &R, a: &A) -> bool
where
    BE: Backend,
    R: GLWEToBackendRef<BE, Rg> + CKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSInfos,
{
    ckks_offset_unary(res, a) == 0 && res.holds_limbs(a)
}

/// Shared unary-op preamble: stamps `src`'s metadata with the budget charged
/// by `offset + extra_charge` and `extra_log_delta` bits moved under
/// `log_delta`, then aligns `src` into `dst` (left shift by
/// `offset + extra_shift`). Validates **before** mutating, so on `Err`
/// (insufficient budget) `dst` is untouched. Returns the computed offset.
///
/// This is the single implementation of the "shift + stamp" sequence the
/// copy/pow2/add-pt/sub-pt into-ops previously hand-rolled (H1 in the 2026-07
/// review was a drift bug in exactly this preamble).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ckks_shift_stamp_unary<BE, M, Dst, Src, Rg: Ring>(
    module: &M,
    op: &'static str,
    dst: &mut Dst,
    src: &Src,
    extra_shift: usize,
    extra_charge: usize,
    extra_log_delta: usize,
    scratch: &mut poulpy_hal::layouts::ScratchArena<'_, BE>,
) -> CKKSResult<()>
where
    BE: Backend,
    M: poulpy_core::GLWEShift<BE, Rg> + ?Sized,
    Dst: GLWEToBackendMut<BE, Rg> + CKKSInfos + SetCKKSInfos,
    Src: GLWEToBackendRef<BE, Rg> + CKKSInfos,
{
    let offset = ckks_offset_unary(dst, src);
    let log_budget = checked_log_budget_sub(op, src.log_budget(), offset + extra_charge)?;
    // Stamp first, and stamp the final metadata: the shift normalizes at
    // `dst.k()`, so the label has to be the width the result will carry, not
    // whatever `dst` held before and not an intermediate. `div_pow2` charges
    // `bits` to the budget and moves them under `log_delta`; doing the second
    // half after the shift would have it round `bits` too low. `offset` is
    // computed against the pre-stamp `dst`.
    dst.set_meta(src.meta());
    dst.set_log_budget(log_budget);
    if extra_log_delta != 0 {
        dst.set_log_delta(src.log_delta() + extra_log_delta);
    }
    module.glwe_lsh(dst, src, offset + extra_shift, scratch);
    Ok(())
}

/// Copies `src` into `dst` with `src`'s metadata: verbatim when `dst` is wide
/// enough, otherwise through [`ckks_shift_stamp_unary`], which charges the
/// offset to the budget and normalizes. Validates before mutating.
pub(crate) fn ckks_copy_stamp_unary<BE, M, Dst, Src, Rg: Ring>(
    module: &M,
    op: &'static str,
    dst: &mut Dst,
    src: &Src,
    scratch: &mut poulpy_hal::layouts::ScratchArena<'_, BE>,
) -> CKKSResult<()>
where
    BE: Backend,
    M: poulpy_core::GLWECopy<BE, Rg> + poulpy_core::GLWEShift<BE, Rg> + ?Sized,
    Dst: GLWEToBackendMut<BE, Rg> + CKKSInfos + SetCKKSInfos,
    Src: GLWEToBackendRef<BE, Rg> + CKKSInfos,
{
    if !ckks_unary_exact(dst, src) {
        return ckks_shift_stamp_unary(module, op, dst, src, 0, 0, 0, scratch);
    }
    // The scratch queries size the copy for the destination as allocated, so it
    // runs before the relabel.
    module.glwe_copy(dst, src, scratch);
    dst.set_meta(src.meta());
    dst.set_log_budget(src.log_budget());
    // The copy is exact: lowering `k` back to `src`'s keeps `src`'s form.
    dst.set_canonical(src.is_canonical());
    Ok(())
}

#[cfg(test)]
mod slots_kind_tests {
    use super::SlotsKind::{self, Complex, Real};

    #[test]
    fn join_keeps_real_only_when_both_operands_are_real() {
        assert_eq!(Real.join(Real), Real);
        assert_eq!(Real.join(Complex), Complex);
        assert_eq!(Complex.join(Real), Complex);
        assert_eq!(Complex.join(Complex), Complex);
    }

    #[test]
    fn meet_keeps_complex_only_when_both_operands_are_complex() {
        assert_eq!(Real.meet(Real), Real);
        assert_eq!(Real.meet(Complex), Real);
        assert_eq!(Complex.meet(Real), Real);
        assert_eq!(Complex.meet(Complex), Complex);
    }

    #[test]
    fn unstated_kind_is_complex() {
        assert_eq!(SlotsKind::default(), Complex);
        assert!(!SlotsKind::default().is_real());
    }
}

#[cfg(test)]
mod offset_tests {
    use super::*;

    fn layout(log_delta: usize, log_budget: usize) -> CKKSLayout {
        CKKSLayout {
            glwe_layout: poulpy_core::layouts::GLWELayout {
                n: Degree(0),
                base2k: Base2K(1),
                k: (log_delta + log_budget).into(),
                rank: Rank(1),
            },
            meta: GLWEPlaintextMeta {
                scale: Scale::Log(log_delta),
                slots: SlotsKind::Complex,
                log_sparsity: 0,
                slot_layout: SlotLayout::Full,
            },
        }
    }

    /// The binary offset charges exactly the natural result width's excess over
    /// the destination, not `min(a.k, b.k)`, which over-charges when deltas
    /// and budgets both differ.
    #[test]
    fn offset_binary_charges_natural_result_width() {
        // Deltas AND budgets differ: natural width = 30 + 20 = 50, while
        // min(a.k, b.k) = 55: the old formula charged 5 spurious bits.
        let a = layout(40, 20); // k = 60
        let b = layout(30, 25); // k = 55
        let res = layout(30, 20); // max_k = 50
        assert_eq!(ckks_offset_binary(&res, &a, &b), 0);

        // A genuinely narrower destination still charges the difference.
        let narrow = layout(30, 12); // max_k = 42
        assert_eq!(ckks_offset_binary(&narrow, &a, &b), 8);

        // Degenerate cases match the old formula: equal budgets…
        let c = layout(40, 25); // k = 65
        let d = layout(30, 25); // k = 55
        assert_eq!(ckks_offset_binary(&narrow, &c, &d), (30 + 25) - 42);
        // …and equal deltas.
        let e = layout(30, 30); // k = 60
        assert_eq!(ckks_offset_binary(&narrow, &d, &e), (30 + 25) - 42);
    }
}
